import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "guide"
    config.task = ml_collections.ConfigDict()
    config.task.name = "stress-strain"

    config.L = 10   # number of steps
    config.M = 100  # number of new samples per step
    config.E = 3    # number of in-context examples
    config.k = 10   # subset size for exact E[max@k] winner weights in score_agents
    config.update_interval = 1  # update w* every update_interval steps from the immediately preceding step's log_probs
    config.in_contexts_selection = "batch-best"  # "batch-best" or "global-best"
    config.greedy = False  # stochastic sampling so M samples from fixed w* are diverse
    config.system_prompts = ml_collections.FieldReference([
        "Apply decomposition as a divide-and-conquer strategy to break this complex problem down into simpler, more manageable parts. Aim to end up with sub-problems that can be understood and solved individually, breaking them down recursively if any part is still too complex. Then combine the individual sub-solutions into a complete solution.",
        "Apply pattern recognition and generalisation by looking for elements that repeat or share similarities across the problem and existing solutions. Bring those separate but similar parts together and generalise them into a single, common approach. Use this generalisation to make your solution both simpler and more powerful.",
        "Apply abstraction by expressing the core idea in this specific context while suppressing details that are irrelevant to it. Preserve only the information and structure that matter for solving the problem, and forget unnecessary noise and complexity. Reason about the problem through this simplified model to build a cleaner, stronger solution.",
        "Apply algorithmic thinking to formulate a sequence of clearly defined, unambiguous steps with clear start and end points. Build on logical rules to make decisions and stitch them together using sequence, selection, iteration, and state. Express the solution as a precise, repeatable procedure that executes actions cleanly to reach the goal.",
        None,
    ], field_type=object)  # list[str | None] of N candidate strategies

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen4-35b-a3b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "low"

    return config
