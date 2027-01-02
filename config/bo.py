import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "bo"
    config.task = ml_collections.ConfigDict()
    config.task.name = "nonlinear-oscillator-2"

    config.L = 100  # total number of outer steps
    config.E = 3    # number of top distinct in-context examples per prompt
    config.B = 10   # samples per BO update
    config.K = 1    # BO updates per outer step
    config.M = config.get_ref("B") * config.get_ref("K")  # number of new samples per outer step
    config.max_steps = 100  # outer steps of recent_prompts retained in BO observations
    config.greedy = False   # greedy decoding (temperature=0.0) in group_generate; False uses default SAMPLING_PARAMS
    config.in_contexts_selection = "batch-best"  # "global-best" or "batch-best"
    config.system_prompts = ml_collections.FieldReference([
        "Keep the core structure of the best example solution and make minor modifications, such as fine-tuning constants, parameters, or local details, to achieve a better result.",
        "Propose a new approach rather than incremental modifications to the example solutions, exploring a fundamentally novel formulation, mechanism, or structure.",
        "Apply first-principles thinking: break the problem down to its fundamental truths rather than prior assumptions, identify the core bottleneck, and overcome it from the ground up.",
        "Identify the distinct ideas or mechanisms across the example solutions and combine them to improve the solution.",
        "Simplify the best example solution by removing redundant complexity, isolating its core mechanism, and producing a clean and robust solution.",
    ], field_type=object)  # list[str] of N strategy system prompts mixed by BO

    config.bo = ml_collections.ConfigDict()
    config.bo.sigma = 0.5              # fixed observation noise std on per-prompt batch top-1 indicators (variance = sigma^2)
    config.bo.H = 10                   # outer steps for observation precision to halve via sigma^2 * 2^(age / H) (None disables decay)
    config.bo.kappa_start = 2.0        # initial UCB exploration coefficient κ (annealed linearly to kappa_end)
    config.bo.kappa_end = 0.0          # final UCB exploration coefficient κ at the last outer step
    config.bo.raw_samples = 1000       # initial simplex samples screened by optimize_acqf
    config.bo.num_restarts = 10        # SLSQP multi-start restarts in optimize_acqf

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen4-35b-a3b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "low"

    return config
