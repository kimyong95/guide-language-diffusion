import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "bo"
    config.task = ml_collections.ConfigDict()
    config.task.name = "nonlinear-oscillator-2"
    config.task.concurrency = 64

    config.L = 100  # total number of steps
    config.M = 100  # number of new samples per step
    config.N = 5    # number of interleaved prompts
    config.B = 10   # samples per BO update

    config.bo = ml_collections.ConfigDict()
    config.bo.noise_variance = 0.5   # observation noise variance
    config.bo.num_candidates = 2000  # random candidates per LogEI maximization
    config.bo.num_starts = 10        # L-BFGS-B restarts per LogEI maximization

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen-next-instruct"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "medium"

    return config
