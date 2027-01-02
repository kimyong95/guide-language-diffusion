import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "scs"
    config.task = ml_collections.ConfigDict()
    config.task.name = "circle-packing"

    config.L = 10   # number of steps
    config.M = 100  # number of new samples per step
    config.E = 3    # number of in-context examples
    config.in_contexts_selection = "best"  # "random" or "best"
    config.system_prompt = ml_collections.FieldReference(
        "Apply the following computational thinking for problem solving:\n\n"
        "**Decomposition**\n\n"
        "Apply decomposition as a divide-and-conquer strategy to break this complex problem down into simpler, more manageable parts. Aim to end up with sub-problems that can be understood and solved individually, breaking them down recursively if any part is still too complex. Then combine the individual sub-solutions into a complete solution.\n\n"
        "**Pattern Recognition and Generalisation**\n\n"
        "Apply pattern recognition and generalisation by looking for elements that repeat or share similarities across the problem and existing solutions. Bring those separate but similar parts together and generalise them into a single, common approach. Use this generalisation to make your solution both simpler and more powerful.\n\n"
        "**Abstraction**\n\n"
        "Apply abstraction by expressing the core idea in this specific context while suppressing details that are irrelevant to it. Preserve only the information and structure that matter for solving the problem, and forget unnecessary noise and complexity. Reason about the problem through this simplified model to build a cleaner, stronger solution.\n\n"
        "**Algorithmic Thinking**\n\n"
        "Apply algorithmic thinking to formulate a sequence of clearly defined, unambiguous steps with clear start and end points. Build on logical rules to make decisions and stitch them together using sequence, selection, iteration, and state. Express the solution as a precise, repeatable procedure that executes actions cleanly to reach the goal.",
        field_type=object,
    )  # str | None system prompt applied to all M samples on prompt_with_rewards steps

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen4-35b-a3b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "low"

    return config
