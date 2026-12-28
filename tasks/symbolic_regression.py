import ast
import asyncio
import dataclasses
import inspect
import json
import math
import os
import re
import subprocess
import sys
import textwrap

from llmsr import code_manipulation, evaluator as llmsr_evaluator

from tasks.common import PROJECT_ROOT, subprocess_run


class SymbolicRegression:
    """Scientific equation discovery task PROBLEM_NAME of LLM-SR (Shojaee et al., 2025).

    The prompt uses LLM-SR's LocalLLM instruction (with its 30-space typo collapsed via inspect.cleandoc) and the
    specification's preface and linear seed equation inside a ```python block, for the first generation of sequential
    conditioned sampling (SCS), followed by IN_CONTEXT_PROMPT_TEMPLATE with previous candidates and their MSEs for
    later generations.

    Each candidate's equation body is spliced into the specification template using llmsr.code_manipulation and
    llmsr.evaluator._sample_to_program, then evaluated with the specification's @evaluate.run function (BFGS parameter
    fitting on data/{PROBLEM_NAME}/train.csv) in a fresh subprocess killed after TIMEOUT seconds, concurrency at a time.
    [ours] Subprocess execution replaces multiprocessing fork to stay safe alongside GPU workers. The reward is -MSE,
    higher is better.

    Attributes:
        concurrency: int, candidates evaluated at once
        function_to_evolve: str, name of the @equation.evolve function in the specification
        function_to_run: str, name of the @evaluate.run function in the specification
        template: code_manipulation.Program, parsed specification program
        data_path: str, path to data/{PROBLEM_NAME}/train.csv
        instruction: str, the prompt of SCS's first generation
    """

    PROBLEM_NAME = None  # Subdirectory/spec stem under LLMSR_DIR, e.g. "oscillator1".
    LLMSR_DIR = os.path.join(PROJECT_ROOT, "baselines/LLM-SR")
    TIMEOUT = 30.0
    INSTRUCTION = inspect.cleandoc("""
        You are a helpful assistant tasked with discovering mathematical function structures for scientific systems. Complete the 'equation' function below, considering the physical meaning and relationships of inputs.

        ```python
        {program}
        ```
    """)
    PROMPT_TEMPLATE = inspect.cleandoc("""
        {instruction}

        Write your solution in a Python code block.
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
        This solution, solution {index}, got an MSE of {metric}.
    """)
    CODE_BLOCK = re.compile(r"```python\n?(.*?)```", re.DOTALL)
    EVALUATE_SCRIPT = inspect.cleandoc("""
        import json
        import sys
        import numpy as np
        import pandas as pd

        def evaluate(program, data_path, function_to_run):
            data = np.array(pd.read_csv(data_path))
            dataset = {"inputs": data[:, :-1], "outputs": data[:, -1].reshape(-1)}
            namespace = {}
            exec(program, namespace)
            score = namespace[function_to_run](dataset)
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"invalid score: {score!r}")
            return float(score)

        try:
            print(json.dumps({"reward": evaluate(sys.stdin.read(), *sys.argv[1:])}))
        except Exception as exception:
            print(json.dumps({"error": repr(exception)}))
    """)

    def __init__(self, concurrency: int):
        """Loads the LLM-SR numpy specification, training data path, and instruction for PROBLEM_NAME.

        Args:
            concurrency: int, candidates evaluated at once
        """
        self.concurrency = concurrency
        spec_path = os.path.join(self.LLMSR_DIR, "specs", f"specification_{self.PROBLEM_NAME}_numpy.txt")
        with open(spec_path, encoding="utf-8") as f:
            specification = f.read()
        self.function_to_evolve = next(code_manipulation.yield_decorated(specification, "equation", "evolve"))
        self.function_to_run = next(code_manipulation.yield_decorated(specification, "evaluate", "run"))
        self.template = code_manipulation.text_to_program(specification)
        self.data_path = os.path.join(self.LLMSR_DIR, "data", self.PROBLEM_NAME, "train.csv")
        evolve_function = self.template.get_function(self.function_to_evolve)
        seed_program = str(dataclasses.replace(self.template, functions=[evolve_function])).strip()
        self.instruction = self.INSTRUCTION.format(program=seed_program)

    def prompt(self) -> str:
        """Returns the prompt for the first generation."""
        return self.PROMPT_TEMPLATE.format(instruction=self.instruction)

    def prompt_with_rewards(self, *, responses: list[str] | None = None, contexts: list[str] | None = None, rewards: list[float]) -> str:
        """Every response's code as a solution of one IN_CONTEXT_PROMPT_TEMPLATE with its MSE.

        Args:
            responses: list (G) of str, G ≥ 1, each holding code, or None if contexts is provided
            contexts: list (G) of str, G ≥ 1, extracted code blocks, or None if responses is provided
            rewards: list (G) of float, each response's evaluate (-MSE), finite

        Returns:
            str
        """
        assert (responses is None) != (contexts is None), "Exactly one of responses or contexts must be provided"
        if contexts is None:
            contexts = [self.extract_in_context(response) for response in responses]
        in_contexts = []
        for i, (reward, context) in enumerate(zip(rewards, contexts), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric=-reward, code=context))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.prompt(), item="\n\n\n".join(in_contexts))

    def extract_in_context(self, response: str) -> str | None:
        """Returns the last code block stripped of its python tag, dedented, or None without code."""
        codes = self.CODE_BLOCK.findall(response)
        return (textwrap.dedent(codes[-1]).strip() or None) if codes else None

    def build_program(self, code: str) -> str | None:
        """Splices the candidate's equation body into template; None when empty or calling an ancestor.

        Raises:
            Exception: the code or the spliced program fails to parse, or defines the function more than once
        """
        dedented = textwrap.dedent(code)
        tree = ast.parse(dedented)
        version_pattern = re.compile(rf"^{re.escape(self.function_to_evolve)}(?:_v(\d+))?$")
        matches = [
            (node, match.group(1))
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and (match := version_pattern.match(node.name))
        ]
        if matches:
            target_node, version_str = matches[-1]
            body = code_manipulation.text_to_program(dedented).get_function(target_node.name).body
            version_generated = int(version_str) if version_str is not None else None
        else:
            body = code if code.startswith((" ", "\t")) else textwrap.indent(code, "    ")
            version_generated = 1
        new_function, program = llmsr_evaluator._sample_to_program(body, version_generated, self.template, self.function_to_evolve)
        if not new_function.body.strip() or llmsr_evaluator._calls_ancestor(program, self.function_to_evolve):
            return None
        return program

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses with evaluate_one_async, concurrency at a time, blocking until all are done.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's -MSE, higher is better; -inf where invalid or failing
        """
        semaphore = asyncio.Semaphore(self.concurrency)

        async def evaluate_async():
            return await asyncio.gather(*(self.evaluate_one_async(response, semaphore) for response in responses))

        return asyncio.run(evaluate_async())

    async def evaluate_one_async(self, response: str, semaphore: asyncio.Semaphore) -> float:
        """Runs the candidate's spliced program with EVALUATE_SCRIPT in a fresh subprocess and returns -MSE.

        Args:
            response: str, holding the equation function or body
            semaphore: asyncio.Semaphore, held during the subprocess evaluation

        Returns:
            -MSE; -inf without valid code, for nonfinite MSE or when evaluation raises or times out.
        """
        code = self.extract_in_context(response)
        if not code:
            return -math.inf
        try:
            program = self.build_program(code)
        except Exception as exception:
            print(f"{type(self).__name__}.build_program failed: {exception!r}", file=sys.stderr)
            return -math.inf
        if program is None:
            return -math.inf
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        async with semaphore:
            try:
                stdout = await asyncio.wait_for(subprocess_run(
                    [sys.executable, "-c", self.EVALUATE_SCRIPT, self.data_path, self.function_to_run],
                    input=program.encode(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                ), self.TIMEOUT)
                result = json.loads(stdout.decode().splitlines()[-1])
                if "error" in result:
                    raise RuntimeError(result["error"])
                reward = float(result["reward"])
            except Exception as exception:
                print(f"{type(self).__name__}.evaluate_one_async failed: {exception!r}", file=sys.stderr)
                return -math.inf
        return reward if math.isfinite(reward) else -math.inf


class NonlinearOscillator1(SymbolicRegression):
    """Damped nonlinear oscillator 1 acceleration skeleton discovery (inputs: x, v)."""

    PROBLEM_NAME = "oscillator1"


class NonlinearOscillator2(SymbolicRegression):
    """Damped nonlinear oscillator 2 acceleration skeleton discovery (inputs: t, x, v)."""

    PROBLEM_NAME = "oscillator2"


class BacterialGrowth(SymbolicRegression):
    """E. coli bacterial growth rate skeleton discovery (inputs: b, s, temp, pH)."""

    PROBLEM_NAME = "bactgrow"


class StressStrain(SymbolicRegression):
    """Aluminium rod stress-strain skeleton discovery (inputs: strain, temp)."""

    PROBLEM_NAME = "stressstrain"
