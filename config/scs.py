import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "scs"
    config.task = ml_collections.ConfigDict()
    config.task.name = "circle-packing"

    config.L = 100  # number of steps
    config.M = 100  # number of new samples per step
    config.E = 3    # number of in-context examples
    config.in_contexts_selection = "best"  # "random" or "best"
    config.system_prompts = ml_collections.FieldReference([
        "Keep the core structure of the best example solution and make minor modifications, such as fine-tuning constants, parameters, or local details, to achieve a better result.",
        "Propose a new approach rather than incremental modifications to the example solutions, exploring a fundamentally novel formulation, mechanism, or structure.",
        "Apply first-principles thinking: break the problem down to its fundamental truths rather than prior assumptions, identify the core bottleneck, and overcome it from the ground up.",
        "Identify the distinct ideas or mechanisms across the example solutions and combine them to improve the solution.",
        "Simplify the best example solution by removing redundant complexity, isolating its core mechanism, and producing a clean and robust solution.",
    ], field_type=object)  # list[str] of N strategies (M // N samples each), or None

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen4-35b-a3b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "low"

    return config
