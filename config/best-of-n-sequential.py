import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "best-of-n-sequential"
    config.task = ml_collections.ConfigDict()
    config.task.name = "circle-packing"

    config.L = 1000  # total number of evaluations
    config.E = 3     # number of in-context examples per prompt
    config.log_responses_every = 100  # evaluations per log of the responses

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen4-35b-a3b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "low"

    return config
