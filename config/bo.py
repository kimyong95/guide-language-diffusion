import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "bo"
    config.task = ml_collections.ConfigDict()
    config.task.name = "nonlinear-oscillator-2"
    config.task.concurrency = 64

    config.L = 100       # total number of steps (L * M total evaluations)
    config.L_init = 10   # initial best-of-n steps (L_init * M evaluations under RAW_SAMPLING_PARAMS)
    config.M = 100       # samples per step (iid for l < L_init; sequential greedy BO for l >= L_init)
    config.N = 5         # max number of prompt distributions in the pool
    config.E = 3         # number of in-context examples per prompt

    config.temperature = 0.0  # BO mode sampling temperature (0 decodes greedily)

    config.bo = ml_collections.ConfigDict()
    config.bo.prior_scale = 1.0     # prior mean alignment with normalized prompt-best rewards
    config.bo.length_scale = 0.0    # <= 0 defaults to sqrt(n)
    config.bo.noise_variance = 0.0  # observation noise variance
    config.bo.num_candidates = 2000 # random candidates per LogEI maximization
    config.bo.num_starts = 10       # L-BFGS-B restarts per LogEI maximization

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen-next-instruct"
    config.model.quant = "auto"  # "auto" (by GPU sm), "int4", "fp8", or "nvfp4"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "medium"

    return config
