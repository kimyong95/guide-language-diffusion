import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "bo"
    config.task = ml_collections.ConfigDict()
    config.task.name = "nonlinear-oscillator-2"
    config.task.concurrency = 64

    config.L = 100  # total number of steps
    config.N = 5    # number of recent distinct prompts to mix
    config.E = 3    # number of in-context examples per prompt
    config.B = 10   # samples per BO update
    config.K = 10   # BO updates per step
    config.M = config.get_ref("B") * config.get_ref("K")  # number of new samples per step

    config.bo = ml_collections.ConfigDict()
    config.bo.noise_variance = 0.5   # observation noise variance
    config.bo.kappa = 2.0            # UCB exploration weight
    config.bo.num_candidates = 2000  # random candidates per UCB maximization
    config.bo.num_starts = 10        # Adam starts per UCB maximization

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen-next-instruct"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "medium"
    config.model.sampling_params = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}

    return config
