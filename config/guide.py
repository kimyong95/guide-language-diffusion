import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "guide"
    config.task = ml_collections.ConfigDict()
    config.task.name = "stress-strain"

    config.L = 100  # number of steps
    config.M = 10   # number of new samples per step
    config.E = 3    # number of in-context examples
    config.ema = 0.2  # EMA step size η in g_ema = (1 - η) * g_ema + η * (g - mean(g))
    config.in_contexts_selection = "batch-best"  # "batch-best" or "global-best"
    config.scale = 1.0  # radius R in w* = (1/N) 1 + R * g_ema / ||g_ema||_2 (sqrt(N - 1/N) ≈ 2.19089)
    config.greedy = False  # stochastic sampling so M samples from fixed w* are diverse
    config.system_prompts = ml_collections.FieldReference([
        "Keep the core structure of the best example solution and make minor modifications, such as fine-tuning constants, parameters, or local details, to achieve a better result.",
        "Propose a new approach rather than incremental modifications to the example solutions, exploring a fundamentally novel formulation, mechanism, or structure.",
        "Apply first-principles thinking: break the problem down to its fundamental truths rather than prior assumptions, identify the core bottleneck, and overcome it from the ground up.",
        "Identify the distinct ideas or mechanisms across the example solutions and combine them to improve the solution.",
        "Simplify the best example solution by removing redundant complexity, isolating its core mechanism, and producing a clean and robust solution.",
    ], field_type=object)  # list[str] of N candidate strategies

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen4-35b-a3b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "low"

    return config
