import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "bo-sequential"
    config.task = ml_collections.ConfigDict()
    config.task.name = "nonlinear-oscillator-2"

    config.L = 1000  # total number of evaluations
    config.N = 5     # number of recent distinct prompts to mix
    config.E = 3     # number of in-context examples per prompt
    config.log_responses_every = 100  # evaluations per log of the responses

    config.bo = ml_collections.ConfigDict()
    config.bo.num_candidates = 2000  # candidate weights per proposal

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen4-35b-a3b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "low"

    return config
