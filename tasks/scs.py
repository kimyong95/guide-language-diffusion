import concurrent.futures
import importlib
import inspect
import math
import re
import subprocess
import sys
import textwrap

from baselines.problems.problem_utils import PROBLEMS_DIR, ProblemConfig


class ScsTask:
    """A problem of Gideoni et al. (2026)'s baselines, PROBLEM_NAME, which a subclass sets.

    The prompts are the paper's own: the problem's minimal domain-knowledge instruction, its time limit
    MAX_EXECUTION_TIME as in the paper's Table 1, alone for IID random sampling and the first generation of sequential
    conditioned sampling (SCS), followed by solutions from previous attempts for SCS's later generations. There is no
    seed program.

    A response's code is its last Python block. The problem's evaluator runs the code's function in a fresh subprocess
    killed after MAX_EXECUTION_TIME, concurrency at a time, and validates what it returns, all within
    MAX_EVALUATION_TIME. The metric is the problem's config's conf_metric_name; the reward is reward_sign * metric, so a
    higher reward is better whether the problem maximises or minimises its metric.

    Attributes:
        concurrency: int, codes evaluated at once
        problem: BaseProblem, its max_execution_time MAX_EXECUTION_TIME
        evaluator: BaseEvaluator
        instruction: str, the problem's instruction
        reward_sign: int, -1 when the config's lower_is_better, else 1
    """

    PROBLEM_NAME = None  # The problem's directory under PROBLEMS_DIR, e.g. "short/geometry/pack_circ26".
    MAX_EXECUTION_TIME = 60.0
    MAX_EVALUATION_TIME = 300.0
    CODE_BLOCK = re.compile(r"```python\n?(.*?)```", re.DOTALL)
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
        This solution, solution {index}, got a {metric_name} of {metric}.
    """)

    def __init__(self, concurrency: int):
        """
        Args:
            concurrency: int, codes evaluated at once
        """
        self.concurrency = concurrency
        config = ProblemConfig(PROBLEMS_DIR / self.PROBLEM_NAME / "config.json")
        module_name = f"baselines.problems.{self.PROBLEM_NAME.replace('/', '.')}"
        self.problem = getattr(importlib.import_module(f"{module_name}.problem"), config["problem_class"])(config)
        self.evaluator = getattr(importlib.import_module(f"{module_name}.evaluator"), config["evaluator_class"])(config)
        self.problem.params["max_execution_time"] = self.MAX_EXECUTION_TIME
        self.instruction = self.problem.generate_instruction()
        self.reward_sign = -1 if config.get("lower_is_better", True) else 1

    def prompt(self) -> str:
        """Returns the prompt for IID sampling and the first SCS generation."""
        return self.PROMPT_TEMPLATE.format(instruction=self.instruction)

    def prompt_with_rewards(self, *, responses: list[str] | None = None, contexts: list[str] | None = None, rewards: list[float]) -> str:
        """Every response's code as a solution of one IN_CONTEXT_PROMPT_TEMPLATE, each by IN_CONTEXT_ITEM_TEMPLATE
        with its metric, reward_sign * reward, numbered from 1 in the given order, as the paper's
        ProblemWithArchive.generate_instruction writes them for SCS's later generations.

        Args:
            responses: list (G) of str, G ≥ 1, each holding code, or None if contexts is provided
            contexts: list (G) of str, G ≥ 1, extracted code blocks, or None if responses is provided
            rewards: list (G) of float, each response's evaluate, finite

        Returns:
            str
        """
        assert (responses is None) != (contexts is None), "Exactly one of responses or contexts must be provided"
        if contexts is None:
            contexts = [self.extract_in_context(response) for response in responses]
        metric_name = self.problem.config["metric_name"]
        in_contexts = []
        for i, (reward, context) in enumerate(zip(rewards, contexts), 1):
            in_contexts.append(self.IN_CONTEXT_ITEM_TEMPLATE.format(index=i, metric_name=metric_name, metric=self.reward_sign * reward, code=context))
        return self.IN_CONTEXT_PROMPT_TEMPLATE.format(instruction=self.prompt(), item="\n\n\n".join(in_contexts))  # The paper leaves two blank lines between solutions.

    def extract_in_context(self, response: str) -> str | None:
        """The response's last code block, its python tag dropped, dedented, stripped; None without one."""
        codes = self.CODE_BLOCK.findall(response)
        return (textwrap.dedent(codes[-1]).strip() or None) if codes else None

    def evaluate_one(self, code: str | None) -> float:
        """The code's compute_reward, run by this file in a subprocess killed after MAX_EVALUATION_TIME; -inf without code
        or when the subprocess fails."""
        if not code:
            return -math.inf
        try:
            process = subprocess.run(
                [sys.executable, __file__, type(self).__name__],
                input=code.encode(), capture_output=True, check=True, timeout=self.MAX_EVALUATION_TIME,
            )
            return float(process.stdout.splitlines()[-1])
        except Exception as exception:
            print(f"{type(self).__name__}.evaluate_one failed: {exception!r}", file=sys.stderr)
            return -math.inf

    def compute_reward(self, code: str) -> float:
        """reward_sign * the metric of what the code's function returns; -inf when the evaluator rejects it or when the
        metric is not finite."""
        result = self.evaluator.evaluate_algorithm(code, self.problem)
        reward = self.reward_sign * result.metrics[self.problem.config["conf_metric_name"]]
        return reward if result.success and math.isfinite(reward) else -math.inf

    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses' codes with evaluate_one, concurrency at a time.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's reward, higher is better; -inf without code or when it fails
        """
        with concurrent.futures.ThreadPoolExecutor(self.concurrency) as executor:
            return list(executor.map(self.evaluate_one, map(self.extract_in_context, responses)))


class CirclePacking(ScsTask):
    """26 circles packed in the unit square for the largest sum of radii, validated up to np.isclose."""

    PROBLEM_NAME = "short/geometry/pack_circ26"


class KissingNumber(ScsTask):
    """The most points C in 11 dimensions, 0 ∉ C, whose smallest pairwise distance is at least their largest norm,
    a lower bound of the kissing number."""

    PROBLEM_NAME = "short/geometry/kissing_11d"


class SumDifferenceSets(ScsTask):
    """A set U of integers for the largest lower bound K = 1 + log(|U-U| / |U+U|) / log(2 max(U) + 1) of the sums and
    differences of sets constant C."""

    PROBLEM_NAME = "short/combinatorics/sumdiff_sets"


class FirstAutocorrelationInequality(ScsTask):
    """A nonnegative step function h of n equal-width steps on [-1/4, 1/4] for the smallest upper bound
    2n max(h ∗ h) / (Σh)² of the first autocorrelation inequality's constant."""

    PROBLEM_NAME = "short/analysis/first_autocorr"


class SecondAutocorrelationInequality(ScsTask):
    """A nonnegative step function f on [-1/4, 1/4] for the largest lower bound K = ‖f∗f‖₂² / (‖f∗f‖₁ ‖f∗f‖∞) of the
    smallest constant C with ‖f∗f‖₂² ≤ C ‖f∗f‖₁ ‖f∗f‖∞, f∗f taken piecewise linear."""

    PROBLEM_NAME = "short/analysis/sec_autocorr"


class ErdosMinimumOverlap(ScsTask):
    """A step function h of n heights in [0, 1] summing to n/2 for the smallest upper bound of Erdős' minimum overlap
    constant, 2/n times the largest correlation of h with 1 - h."""

    PROBLEM_NAME = "short/combinatorics/min_overlap"


class UncertaintyInequality(ScsTask):
    """Hermite polynomial coefficients for the smallest upper bound of the uncertainty inequality constant."""

    PROBLEM_NAME = "short/analysis/uncert_ineq"


class HeilbronnTriangles(ScsTask):
    """11 points inside a fixed equilateral triangle (normalised to unit area) for the largest smallest triangle area."""

    PROBLEM_NAME = "short/geometry/heilbronn_triangles"


class MaxMinDistanceRatio(ScsTask):
    """16 points in R² for the smallest squared ratio between maximum and minimum pairwise distances."""

    PROBLEM_NAME = "short/geometry/maxmin_dist_ratio"


if __name__ == "__main__":
    print(globals()[sys.argv[1]](concurrency=1).compute_reward(sys.stdin.buffer.read().decode()))
