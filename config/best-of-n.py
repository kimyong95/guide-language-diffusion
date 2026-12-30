import ml_collections

def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "best-of-n"
    config.task = ml_collections.ConfigDict()
    config.task.name = "circle-packing"

    config.L = 100  # number of steps
    config.M = 100  # number of new samples per step
    config.E = 3    # number of in-context examples

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen4-35b-a3b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "low"
    config.model.sampling = "default"

    return config
