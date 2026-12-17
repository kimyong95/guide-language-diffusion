import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "bo-sequential-beta-story"
    config.task = ml_collections.ConfigDict()
    config.task.name = "story"
    config.task.concurrency = 64

    config.L = 100              # number of iterations (L * M total evaluations)
    config.M = 100              # batch size: beta proposals per iteration
    config.N = 15               # number of top distinct responses maintained (must be divisible by E)
    config.E = 3                # number of in-context examples per prompt (n = N // E prompts)
    config.log_table_every = 5  # flush incremental wandb tables every K iterations

    config.temperature = 0.0    # 0 decodes greedily (ignored if use_default_sampling_params=True)
    config.use_default_sampling_params = False  # True uses pipeline.SAMPLING_PARAMS; False uses RAW_SAMPLING_PARAMS at config.temperature

    config.bo = ml_collections.ConfigDict()
    config.bo.prior_scale = 1.0      # linear prior alignment with standardized response rewards r_tilde (0 = zero prior)
    config.bo.length_scale = 0.0     # <= 0 defaults to sqrt(N)
    config.bo.noise_variance = 0.0   # observation noise variance (beta -> reward is stochastic over random groupings)
    config.bo.num_candidates = 2000  # random sphere candidates per LogEI maximization
    config.bo.num_starts = 10        # L-BFGS-B restarts per LogEI maximization

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen3.5-4b"
    config.model.quant = "auto"  # "auto" (by GPU sm), "int4", "fp8", or "nvfp4"
    config.model.max_new_tokens = 256
    config.model.enable_thinking = False
    config.model.reasoning_effort = "medium"

    return config
