import atexit
import concurrent.futures
import inspect
import json
import math
import os
import queue
import random
import select
import subprocess
import sys

import pandas as pd

import torch
from pymatgen.core import Composition, Structure

from tasks.common import PROJECT_ROOT, load_module


class CrystalStructurePrediction:
    """The ground state of COMPOUND, which a subclass sets, a crystal structure prediction (CSP) task of MatLLMSearch
    (Gan et al., 2025), prompted and scored as its CSP mode is.

    The prompts are MatLLMSearch's CSP prompt, PROMPT_PATTERN_CSP of its config.py, for REPRODUCTION_SIZE structures in
    its JSON of POSCAR strings, with structures for reference as its StructureGenerator writes them: up to PARENT_SIZE
    seeds drawn at random for the first generation of sequential conditioned sampling (SCS), and the previous
    responses' structures, highest reward first and without their E_d, for its later generations. The seeds are
    MatLLMSearch's CSP seeds, the first MAX_SEEDS structures of SEED_PATH, shuffled with RANDOM_SEED, of COMPOUND's
    composition or unit-cell pattern. [ours] REPRODUCTION_SIZE is 1 instead of MatLLMSearch's 5, and its seed loader's
    filter of 3 to 6 elements, which leaves binary compounds without seeds, is not applied.

    A response's structure is the first one MatLLMSearch's StructureGenerator keeps from it whose composition matches
    COMPOUND or its unit-cell pattern, as matches_composition or matches_unit_cell_pattern requires: a "poscar" JSON
    string, its escapes undone, its element and count lines rebuilt from its coordinate lines' elements, parsed by
    pymatgen, with at least one atom, a volume below 30 Å³ per atom and a 3D periodic lattice. [ours] MatLLMSearch
    keeps every such structure.

    A structure is scored by MatLLMSearch's own MaterialsOracle, constructed as its CSP mode constructs it, on the first
    visible GPU: its StabilityCalculator relaxes the structure with CHGNet 0.3.0, graph cutoffs of 6 Å for atoms and
    3 Å for bonds, FIRE with the cell relaxed to forces of 0.1 eV/Å in at most 500 steps, and its EHullCalculator takes
    the decomposition energy E_d of the relaxed structure above PHASE_DIAGRAM_PATH, the Materials Project's patched
    phase diagram of 2023-02-07, in eV/atom, negative below the hull. The reward is -E_d; -inf when the oracle finds
    the structure invalid, its CHGNet energy before relaxation or its E_d not finite, or its relaxation over
    MatLLMSearch's 120 s limit, which MatLLMSearch applies only once the relaxation ends.

    Each of concurrency long-lived processes of ORACLE_PYTHON, the pixi environment matllmsearch's, holds its own
    MaterialsOracle, its own CHGNet on one GPU and its own phase diagram in memory, and scores one structure at a time.
    Oracle i takes visible GPU i modulo their number, its CUDA_VISIBLE_DEVICES counting from 0 as the clients of an
    MPS daemon on the visible GPUs count them, as tasks_server.py's setup_mps provides. An oracle that exits or gives
    no reply within TIMEOUT seconds is restarted on the same GPU, its structure scoring -inf; all are killed at exit.

    Attributes:
        concurrency: int, structures scored at once
        composition: Composition, COMPOUND's
        prompt_template: str, MatLLMSearch's PROMPT_PATTERN_CSP
        data_loader: module, MatLLMSearch's data_loader.py, for its composition matching
        structure_generator: MatLLMSearch's StructureGenerator for fmt "poscar", without its LLM, for its POSCAR
          strings and parsing
        seeds:list of Structure, MatLLMSearch's CSP seeds of COMPOUND
        oracles: queue.Queue of subprocess.Popen, the idle ORACLE_SCRIPT processes
    """

    COMPOUND = None  # The unit cell's composition, e.g. "KZnF3".
    MATLLMSEARCH_DIR = os.path.join(PROJECT_ROOT, "baselines/MatLLMSearch")
    SEED_PATH = os.path.join(MATLLMSEARCH_DIR, "data/band_gap_processed_5000.csv")
    RANDOM_SEED = 42
    MAX_SEEDS = 50
    PARENT_SIZE = 2
    REPRODUCTION_SIZE = 1
    PHASE_DIAGRAM_PATH = os.path.join(MATLLMSEARCH_DIR, "data/2023-02-07-ppd-mp.pkl.gz")
    # CHGNet's nvidia-ml-py3 overwrites the pynvml module SGLang needs, so CHGNet lives in its own environment.
    ORACLE_PYTHON = os.path.join(PROJECT_ROOT, ".pixi/envs/matllmsearch/bin/python")
    # The environment's own activation value, whose libcuda matches the MPS server's.
    ORACLE_LD_LIBRARY_PATH = os.path.join(PROJECT_ROOT, ".pixi/envs/matllmsearch/cuda-compat")
    TIMEOUT = 600.0
    ORACLE_SCRIPT = inspect.cleandoc("""
        import json
        import os
        import sys

        replies = os.fdopen(os.dup(1), "w")
        os.dup2(2, 1)  # MatLLMSearch, CHGNet and ASE print their progress to stdout.
        sys.path.insert(0, sys.argv[1])
        from pymatgen.core import Structure
        from src.utils.materials_oracle import MaterialsOracle

        oracle = MaterialsOracle(opt_goal="e_hull_distance", mlip="orb-v3", ppd_path=sys.argv[2], device="cuda")
        print(json.dumps({"ready": True}), file=replies, flush=True)
        for line in sys.stdin:
            try:
                [evaluation] = oracle.evaluate([Structure.from_str(line, fmt="json")])
                reply = {"valid": bool(evaluation.valid), "objective": float(evaluation.objective)}
            except Exception as exception:
                reply = {"error": repr(exception)}
            print(json.dumps(reply), file=replies, flush=True)
    """)

    def __init__(self, concurrency: int):
        """Loads MatLLMSearch's prompt template, its data_loader.py, its StructureGenerator and its CSP seeds, and
        starts concurrency oracles, blocking until all are ready.

        Args:
            concurrency: int, structures scored at once, each by its own oracle process

        Raises:
            TimeoutError: an oracle is not ready within TIMEOUT seconds
            EOFError: an oracle exits while starting
        """
        self.concurrency = concurrency
        self.composition = Composition(self.COMPOUND)
        self.prompt_template = load_module(os.path.join(self.MATLLMSEARCH_DIR, "src/utils/config.py")).PROMPT_PATTERN_CSP
        self.data_loader = load_module(os.path.join(self.MATLLMSEARCH_DIR, "src/utils/data_loader.py"))
        StructureGenerator = load_module(os.path.join(self.MATLLMSEARCH_DIR, "src/utils/structure_generator.py"), without_relative_imports=True).StructureGenerator
        self.structure_generator = StructureGenerator.__new__(StructureGenerator)  # Its __init__ builds its LLM.
        self.structure_generator.fmt = "poscar"
        self.seeds = self.load_seeds()
        devices = [str(i) for i in range(torch.cuda.device_count())]
        self.oracles = queue.Queue()
        atexit.register(self.close)
        for oracle in [self.launch_oracle(devices[i % len(devices)]) for i in range(concurrency)]:
            self.read_reply(oracle)
            self.oracles.put(oracle)

    def launch_oracle(self, device: str) -> subprocess.Popen:
        """Starts ORACLE_SCRIPT in a new process of ORACLE_PYTHON on the device, as its CUDA_VISIBLE_DEVICES, without
        the caller's PYTHONPATH and with ORACLE_LD_LIBRARY_PATH as LD_LIBRARY_PATH; it replies {"ready": true} once its
        MaterialsOracle is built.

        Returns:
            subprocess.Popen, with the device as its attribute device
        """
        env = {
            **{k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            "CUDA_VISIBLE_DEVICES": device, "LD_LIBRARY_PATH": self.ORACLE_LD_LIBRARY_PATH, "OMP_NUM_THREADS": "1",
        }
        oracle = subprocess.Popen(
            [self.ORACLE_PYTHON, "-c", self.ORACLE_SCRIPT, self.MATLLMSEARCH_DIR, self.PHASE_DIAGRAM_PATH], cwd=self.MATLLMSEARCH_DIR,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, bufsize=0,
        )
        oracle.device = device
        return oracle

    def close(self):
        """Kills every idle oracle; registered at construction to run at exit, before the MPS daemon quits."""
        while not self.oracles.empty():
            oracle = self.oracles.get()
            oracle.kill()
            oracle.wait()

    def read_reply(self, oracle: subprocess.Popen) -> dict:
        """The oracle's next reply, one JSON line, waiting at most TIMEOUT seconds.

        Raises:
            TimeoutError: no reply within TIMEOUT seconds
            EOFError: the oracle exited
        """
        if not select.select([oracle.stdout], [], [], self.TIMEOUT)[0]:
            raise TimeoutError(f"no reply within {self.TIMEOUT} s")
        line = oracle.stdout.readline()
        if not line:
            raise EOFError(f"oracle exited with code {oracle.wait()}")
        return json.loads(line)

    def load_seeds(self) -> list[Structure]:
        """MatLLMSearch's CSP seeds of COMPOUND, as its MatLLMSearchCSP._load_target_compound_structures loads them
        without the filter of 3 to 6 elements.

        Returns:
            list (≤ MAX_SEEDS) of Structure, SEED_PATH's structures shuffled with RANDOM_SEED, of COMPOUND's composition
            or unit-cell pattern
        """
        df = pd.read_csv(self.SEED_PATH)
        df["structure"] = df["structure"].apply(lambda x: Structure.from_str(x, fmt="json") if pd.notna(x) else None)
        df = df.dropna(subset=["structure"]).sample(frac=1, random_state=self.RANDOM_SEED)
        seeds = [
            structure for structure in df["structure"]
            if self.data_loader.matches_unit_cell_pattern(structure.composition, self.composition)
            or self.data_loader.matches_composition(structure.composition, self.composition)
        ]
        return seeds[:self.MAX_SEEDS]

    def prompt(self) -> str:
        """prompt_with_references of up to PARENT_SIZE seeds drawn at random, the prompt of SCS's first generation."""
        return self.prompt_with_references(random.sample(self.seeds, min(self.PARENT_SIZE, len(self.seeds))))

    def prompt_with_rewards(self, *, responses: list[str] | None = None, contexts: list[str] | None = None, rewards: list[float]) -> str:
        """following MatLLMSearch that does NOT include the reward (E_d) in the prompt

        Args:
            responses: list (G) of str, G ≥ 1, each holding a valid structure, or None if contexts is provided
            contexts: list (G) of str, G ≥ 1, extracted POSCAR strings, or None if responses is provided
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        assert (responses is None) != (contexts is None), "Exactly one of responses or contexts must be provided"
        if contexts is None:
            structures = [self.parse_structure(response) for response in responses]
        else:
            structures = [Structure.from_str(context, fmt="poscar") for context in contexts]
        ranked = sorted(zip(rewards, structures), key=lambda item: item[0], reverse=True)
        return self.prompt_with_references([structure for _, structure in ranked])

    def prompt_with_references(self, structures: list[Structure]) -> str:
        """PROMPT_PATTERN_CSP for COMPOUND and REPRODUCTION_SIZE, with the structures for reference in the JSON that
        MatLLMSearch's StructureGenerator._structures_to_json writes: each one's reduced formula and its
        StructureGenerator._to_poscar_string, keyed by its index."""
        references = {str(i): {"formula": structure.composition.reduced_formula, "poscar": self.structure_generator._to_poscar_string(structure)} for i, structure in enumerate(structures)}
        return self.prompt_template.format(compound=self.COMPOUND, rep_size=self.REPRODUCTION_SIZE, fmt="poscar", input=json.dumps(references, indent=2))

    def extract_in_context(self, response: str) -> str | None:
        """Returns the POSCAR text shown in the reference prompt."""
        structure = self.parse_structure(response)
        return self.structure_generator._to_poscar_string(structure) if structure is not None else None

    def parse_structure(self, response: str) -> Structure | None:
        """The first structure MatLLMSearch's StructureGenerator._parse_single_response keeps from the response whose
        composition matches COMPOUND or its unit-cell pattern; None without one."""
        structures = self.structure_generator._parse_single_response(response)
        return next(
            (
                structure for structure in structures
                if self.data_loader.matches_composition(structure.composition, self.composition)
                or self.data_loader.matches_unit_cell_pattern(structure.composition, self.composition)
            ),
            None,
        )

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses with evaluate_one, concurrency at a time, blocking until all are done.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's -E_d in eV/atom, higher is better; -inf where it is invalid or fails
        """
        with concurrent.futures.ThreadPoolExecutor(self.concurrency) as executor:
            return list(executor.map(self.evaluate_one, responses))

    def evaluate_one(self, response: str) -> float:
        """Scores the response's structure on an idle oracle, which is restarted when it exits or gives no reply within
        TIMEOUT seconds.

        Args:
            response: str, holding structures in MatLLMSearch's JSON

        Returns:
            -E_d in eV/atom; -inf without a structure parse_structure keeps, for one the oracle finds invalid or when
            any step raises, with exceptions printed to stderr.

        Raises:
            TimeoutError: a restarted oracle is not ready within TIMEOUT seconds
            EOFError: a restarted oracle exits while starting
        """
        structure = self.parse_structure(response)
        if structure is None:
            return -math.inf
        oracle = self.oracles.get()
        try:
            os.sched_setaffinity(oracle.pid, os.sched_getaffinity(0))  # The oracle runs on the calling thread's cores.
            oracle.stdin.write(structure.to_json().encode() + b"\n")
            reply = self.read_reply(oracle)
        except (OSError, TimeoutError, EOFError) as exception:
            print(f"{type(self).__name__}.evaluate_one failed, restarting its oracle: {exception!r}", file=sys.stderr)
            oracle.kill()
            oracle.wait()
            oracle = self.launch_oracle(oracle.device)
            self.read_reply(oracle)
            return -math.inf
        finally:
            self.oracles.put(oracle)
        if "error" in reply:
            print(f"{type(self).__name__}.evaluate_one failed: {reply['error']}", file=sys.stderr)
            return -math.inf
        return -reply["objective"] if reply["valid"] and math.isfinite(reply["objective"]) else -math.inf


class CspKZnF3(CrystalStructurePrediction):
    """The ground state of KZnF3, 5 atoms per unit cell."""

    COMPOUND = "KZnF3"


class CspBi2F8(CrystalStructurePrediction):
    """The ground state of Bi2F8, 10 atoms per unit cell."""

    COMPOUND = "Bi2F8"


class CspAg6O2(CrystalStructurePrediction):
    """The ground state of Ag6O2, 8 atoms per unit cell."""

    COMPOUND = "Ag6O2"
