import asyncio
import csv
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap

from tasks.common import PROJECT_ROOT, subprocess_run


class AnalogueCircuit:
    """An opamp's netlist for task TASK_ID of AnalogCoder-Pro's (Lai et al., 2026) benchmark, which a subclass sets,
    scored by the benchmark's own sizing objective at the netlist's own values.

    [ours] The prompts are PROMPT_TEMPLATE, the task's description in problem_set.tsv with what the objective needs,
    alone for the first generation of sequential conditioned sampling (SCS), followed by netlists from previous attempts
    with their rewards for its later generations.

    A response's netlist is its last code block, PySpice code defining circuit. It runs in its own process of
    EVALUATE_PYTHON, the pixi environment analogcoder's, killed after TIMEOUT seconds, concurrency at a time, through
    the steps of one trial of AnalogCoder-Pro's sizing study, circuit_optimizer_helper's _run_simulation, at the
    netlist's own values: the inputs are biased at the voltage find_dc_operating_point picks for Vout near half the
    supply, and evaluate_circuit measures TARGET, the objective run.py sizes the task for: the DC gain in dB, the GBW in
    MHz with a 10 pF load, or the FoM, GBW in MHz × 100 pF / power in mW with a 100 pF load.

    [ours] In place of run.py's checks before sizing, a netlist is invalid unless it passes these must-checks: it has
    the sources Vinp and Vinn; it holds only MOSFETs of model.py's unmodified nmos_params and pmos_params, given w and l
    alone with 45 nm ≤ L ≤ 1 µm and 1 ≤ W/L ≤ 500, the W/L of MOSFETs in parallel, of one model with the same gate,
    bulk, and drain and source, summed, positive resistors and capacitors, and voltage sources from a node to ground,
    gnd or 0, of 0 to 1.2 V DC and no AC but the inputs' from set_circuit_bias, without raw SPICE, includes or
    libraries, its values as ngspice reads them at the operating point evaluate_circuit scores; evaluate_circuit
    succeeds, with Vdd at 1.2 V, positive power, finite GBW and finite DC gain. All tasks score nonpositive
    DC gain in dB. At 100 Hz, at the
    bias and load evaluate_circuit scores, the differential gain |A_p − A_n| is above 1e-5 and above the common-mode
    gain |A_p + A_n| by 1e-5, the gains problem_check/Opamp.py compares. run.py's repair conversation, its
    parameterization by the model and the Bayesian sizing are left out.

    Attributes:
        concurrency: int, netlists simulated at once
        target: str, "gain", "gbw" or "fom", read from the task's description as run.py's optimize_code reads it
        instruction: str, the prompt of SCS's first generation
    """

    TASK_ID = None  # An Id of problem_set.tsv, e.g. 54.
    ANALOG_CODER_DIR = os.path.join(PROJECT_ROOT, "baselines/AnalogCoderPro")
    TIMEOUT = 120.0
    METRICS = {  # (name, unit, description) of each target
        "gain": ("voltage gain", "dB", "the DC voltage gain in dB from the differential input to Vout"),
        "gbw": ("GBW", "MHz", "the gain-bandwidth product (GBW) in MHz, with a 10 pF load capacitor at Vout"),
        "fom": ("FoM", "MHz·pF/mW", "the figure of merit FoM = GBW (MHz) × load (pF) / power (mW), with a 100 pF load capacitor at Vout"),
    }
    INSTRUCTION = inspect.cleandoc("""
        Design {task}.

        Define only `circuit` in PySpice without running a simulation. Start with this setup.
        ```python
        from PySpice.Spice.Netlist import Circuit
        from model import nmos_params, pmos_params  # 45 nm MOSFETs, threshold voltage 0.22 V

        circuit = Circuit('opamp')
        circuit.model('nmos_model', 'nmos', **nmos_params)
        circuit.model('pmos_model', 'pmos', **pmos_params)
        circuit.V('dd', 'Vdd', circuit.gnd, 1.2)
        circuit.V('inp', 'Vinp', circuit.gnd, 0.6)
        circuit.V('inn', 'Vinn', circuit.gnd, 0.6)
        # Use plain SI numbers (e.g., w=10e-6, l=45e-9; R in ohms like 10e3; C in farads like 1e-12).
        # circuit.MOSFET(name, drain, gate, source, bulk, model='nmos_model', w=10e-6, l=45e-9)
        ```
        Use only MOSFETs (45 nm <= l <= 1e-6, 1 <= w/l <= 500 including parallel devices), positive R/C, and grounded DC voltage sources (0 to 1.2 V).
        The output node is Vout. The inputs' DC voltage is then set for Vout near 0.6 V.
        The metric is {description}; higher is better.
    """)
    PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}

        Explain your design, then write your solution in a Python code block.
    """)
    IN_CONTEXT_PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}

        Here are some example solutions from previous attempts, please improve on them:

        {item}

        Based on the example solutions above, propose an improved solution to the problem.
    """)
    IN_CONTEXT_ITEM_TEMPLATE = inspect.cleandoc("""
        # Solution {index}:
        ```python
        {code}
        ```
        This solution, solution {index}, got a {metric_name} of {metric} {unit}.
    """)
    CODE_BLOCK = re.compile(r"```python\n?(.*?)```", re.DOTALL)
    EVALUATE_PYTHON = os.path.join(PROJECT_ROOT, ".pixi/envs/analogcoder/bin/python")
    EVALUATE_SCRIPT = inspect.cleandoc("""
        import collections
        import json
        import math
        import sys

        from PySpice.Spice.BasicElement import Capacitor, Mosfet, Resistor, VoltageSource
        from PySpice.Unit import u_Hz

        code_path, target, analog_coder_dir = sys.argv[1:]
        sys.path[:0] = [f"{analog_coder_dir}/mosfet_model", f"{analog_coder_dir}/optimize"]
        import circuit_optimizer_helper as helper
        from model import nmos_params, pmos_params

        MODELS = [("nmos", dict(nmos_params)), ("pmos", dict(pmos_params))]  # Copied before the netlist's code runs.
        PARAMETERS = {Mosfet: ("w", "l"), Resistor: ("resistance",), Capacitor: ("capacitance",), VoltageSource: ("dc", "acmag")}

        def within(value, low, high):
            return low * (1 - 1e-9) <= value <= high * (1 + 1e-9)  # ngspice's values carry rounding errors.

        def node(pin):
            name = str(pin.node).lower()  # ngspice's node names ignore case, and its gnd is 0.
            return "0" if name == "gnd" else name

        def is_cmos(circuit):
            return (
                {"Vinp", "Vinn"} <= set(circuit.element_names) and not (circuit.raw_spice or circuit._includes or circuit._libs)
                and all((model.model_type.lower(), model._parameters) in MODELS for model in circuit.models)
                and all(type(element) in PARAMETERS and not element.raw_spice for element in circuit.elements)
                and all(node(element.minus) == "0" for element in circuit.elements if type(element) is VoltageSource)
                and all(
                    {p.attribute_name for p in element._optional_parameters.values() if (value := getattr(element, p.attribute_name)) is not None and value is not False} == {"width", "length"}
                    for element in circuit.elements if type(element) is Mosfet
                )
            )

        def has_cmos_values(circuit):
            simulator = circuit.simulator(temp=25)
            simulator.save_internal_parameters(*(f"@{element.name}[{p}]" for element in circuit.elements for p in PARAMETERS[type(element)]))
            analysis = simulator.operating_point()
            values = {element.name: [float(analysis[f"@{element.name}[{p}]"][0]) for p in PARAMETERS[type(element)]] for element in circuit.elements}
            parallel_ratios = collections.defaultdict(float)  # Σ W/L of the MOSFETs in parallel
            for element in circuit.elements:
                if type(element) is Mosfet:
                    w, l = values[element.name]
                    parallel_ratios[node(element.gate), node(element.bulk), frozenset((node(element.drain), node(element.source))), element.model.lower()] += w / l
            return all(is_cmos_value(element, *values[element.name]) for element in circuit.elements) and all(within(ratio, 1, 500) for ratio in parallel_ratios.values())

        def is_cmos_value(element, *values):
            if type(element) is Mosfet:
                w, l = values
                return within(l, 45e-9, 1e-6) and within(w / l, 1, 500)
            if type(element) is VoltageSource:
                dc, acmag = values
                return within(dc, 0, 1.2) and (acmag == 0 or element.name in ("Vinp", "Vinn"))  # set_circuit_bias gives these AC.
            return values[0] > 0

        def ac_gain(circuit):
            analysis = circuit.simulator(temp=25).ac(start_frequency=100 @ u_Hz, stop_frequency=100 @ u_Hz, number_of_points=1, variation="dec")
            return abs(analysis["vout"].as_ndarray()[0]) / 0.5e-9  # set_circuit_bias's AC input is 0.5 nV a source.

        def evaluate(code_path, target):
            namespace = {}
            exec(open(code_path).read(), namespace)
            circuit = namespace["circuit"]
            if not is_cmos(circuit):
                return None
            v_name = helper._find_input_source(circuit)
            circuit = helper.set_circuit_bias(circuit, v_name, helper.find_dc_operating_point(circuit.simulator(), v_name, circuit))
            reward, info = helper.evaluate_circuit(circuit, target)
            gain = info["gain"]
            if gain is None or not all(map(math.isfinite, (reward, gain, info["gbw"], info["power"]))):
                return None
            if gain <= 0:
                reward = gain
            if not has_cmos_values(circuit):
                return None
            dm_gain = ac_gain(circuit)
            vinn = circuit.element("Vinn")
            vinn.dc_value = vinn.dc_value.replace("ac -0.5n", "ac 0.5n")
            cm_gain = ac_gain(circuit)
            return reward if dm_gain > 1e-5 and dm_gain > cm_gain + 1e-5 else None

        try:
            reward = evaluate(code_path, target)
        except Exception:
            reward = None
        print(json.dumps({"reward": reward}))
    """)

    def __init__(self, concurrency: int):
        """Reads the task's row of problem_set.tsv into the prompt and target.

        Args:
            concurrency: int, netlists simulated at once
        """
        self.concurrency = concurrency
        with open(f"{self.ANALOG_CODER_DIR}/problem_set.tsv") as f:
            row = next(row for row in csv.DictReader(f, delimiter="\t") if int(row["Id"]) == self.TASK_ID)
        task = row["Circuit"].lower()
        self.target = "gain" if "voltage gain" in task else "fom" if "gbw/power" in task else "gbw" if "gbw" in task else "fom"
        self.instruction = self.INSTRUCTION.format(task=row["Circuit"], description=self.METRICS[self.target][2])

    def prompt(self) -> str:
        """Returns the prompt for the first generation."""
        return self.PROMPT_TEMPLATE.format(instruction=self.instruction)

    def prompt_with_rewards(self, *, responses: list[str] | None = None, contexts: list[str] | None = None, rewards: list[float]) -> str:
        """Every response's netlist as a solution of one IN_CONTEXT_PROMPT_TEMPLATE, each by IN_CONTEXT_ITEM_TEMPLATE
        with its reward and corresponding unit, numbered from 1 in the given order.

        Args:
            responses: list (G) of str, G ≥ 1, each holding a netlist, or None if contexts is provided
            contexts: list (G) of str, G ≥ 1, extracted netlists, or None if responses is provided
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        assert (responses is None) != (contexts is None), "Exactly one of responses or contexts must be provided"
        if contexts is None:
            contexts = [self.extract_in_context(response) for response in responses]
        in_contexts = []
        for i, (reward, context) in enumerate(zip(rewards, contexts), 1):
            metric = "gain" if reward <= 0 else self.target
            metric_name, unit, _ = self.METRICS[metric]
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric_name=metric_name, metric=reward, unit=unit, code=context))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.prompt(), item="\n\n\n".join(in_contexts))

    def extract_in_context(self, response: str) -> str | None:
        """The response's last code block, its python tag dropped, dedented, stripped; None without one."""
        codes = self.CODE_BLOCK.findall(response)
        return (textwrap.dedent(codes[-1]).strip() or None) if codes else None

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses with evaluate_one_async, concurrency at a time, blocking until all are done.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's TARGET objective, higher is better; -inf where it is invalid or fails
        """
        semaphore = asyncio.Semaphore(self.concurrency)

        async def evaluate_async():
            return await asyncio.gather(*(self.evaluate_one_async(response, semaphore) for response in responses))

        return asyncio.run(evaluate_async())

    async def evaluate_one_async(self, response: str, semaphore: asyncio.Semaphore) -> float:
        """Simulates the response's netlist with EVALUATE_SCRIPT in a new process of EVALUATE_PYTHON, without the
        caller's LD_LIBRARY_PATH and PYTHONPATH, and returns its TARGET objective.

        Args:
            response: str
            semaphore: asyncio.Semaphore, held during the simulation

        Returns:
            The objective; -inf without code, for a netlist failing a must-check, a nonfinite objective or when the
            process fails, with exceptions printed to stderr.
        """
        code = self.extract_in_context(response)
        if not code:
            return -math.inf
        env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH")}
        async with semaphore:
            with tempfile.TemporaryDirectory() as home:
                try:
                    with open(f"{home}/circuit.py", "w") as f:
                        f.write(code)
                    stdout = await asyncio.wait_for(subprocess_run(
                        [self.EVALUATE_PYTHON, "-c", self.EVALUATE_SCRIPT, f"{home}/circuit.py", self.target, self.ANALOG_CODER_DIR],
                        cwd=home, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                    ), self.TIMEOUT)
                    reward = json.loads(stdout.decode().splitlines()[-1])["reward"]
                except Exception as exception:
                    print(f"{type(self).__name__}.evaluate_one_async failed: {exception!r}", file=sys.stderr)
                    return -math.inf
        return reward if reward is not None and math.isfinite(reward) else -math.inf


class AnalogueCircuit54(AnalogueCircuit):
    """Task 54: a multi-stage opamp of the highest DC voltage gain."""

    TASK_ID = 54


class AnalogueCircuit58(AnalogueCircuit):
    """Task 58: a multi-stage opamp of the highest gain-bandwidth product."""

    TASK_ID = 58


class AnalogueCircuit62(AnalogueCircuit):
    """Task 62: a multi-stage opamp of the highest GBW per power."""

    TASK_ID = 62
