import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "bo-sequential-story"
    config.task = ml_collections.ConfigDict()
    config.task.name = "story"
    config.task.concurrency = 64

    config.L = 1000          # number of sequential BO steps (1 sample per step)
    config.N = 5             # number of prompts in the pool
    config.E = 1             # number of in-context examples per prompt
    config.T = 10            # grace steps: minimum BO steps between pool evictions
    config.init_samples = 10 # raw samples per bootstrap batch until the initial pool is filled
    config.log_table_every = 20  # flush incremental wandb tables every N steps

    config.temperature = 0.0  # 0 decodes greedily

    config.bo = ml_collections.ConfigDict()
    config.bo.kappa = 2.0                # UCB exploration multiplier for proposing u
    config.bo.length_scale = 1.0         # RBF length scale on the unit sphere U
    config.bo.noise_variance = 0.1       # observation noise variance for fresh evaluations
    config.bo.shift_noise = 0.05         # noise variance added to surviving observations upon eviction
    config.bo.min_surviving_energy = 0.05  # minimum surviving squared norm after projecting out evicted slot
    config.bo.max_noise_variance = 10.0    # drop observations whose decayed noise variance exceeds this
    config.bo.num_candidates = 2000
    config.bo.num_starts = 10

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen3.5-4b"
    config.model.quant = "auto"  # "auto" (by GPU sm), "int4", "fp8", or "nvfp4"
    config.model.max_new_tokens = 1024
    config.model.enable_thinking = False
    config.model.reasoning_effort = "medium"

    return config
