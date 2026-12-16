import ml_collections

def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "bo"
    config.task = ml_collections.ConfigDict()
    config.task.name = "nonlinear-oscillator-2"
    config.task.concurrency = 64

    config.L_outer = 100  # number of outer steps, each rebuilding the pool
    config.L_inner = 10  # number of Bayesian optimization steps per outer step
    config.M = 10   # number of new samples per inner step
    config.N = 5    # number of prompts in the pool
    config.E = 3    # number of in-context examples per prompt

    config.temperature = 0.0  # 0 decodes greedily

    config.bo = ml_collections.ConfigDict()
    config.bo.kappa = 2.0
    config.bo.noise_variance = 0.1
    config.bo.num_candidates = 2000
    config.bo.num_starts = 10

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen-next-instruct"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "medium"

    return config
