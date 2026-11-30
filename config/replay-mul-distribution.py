import ml_collections

def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "replay-mul-distribution"
    config.task = ml_collections.ConfigDict()
    config.task.name = "story"
    config.task.concurrency = 32

    config.L = 100  # number of steps
    config.M = 100  # number of new samples per step
    config.N = 5    # number of distributions in the base distribution's product, at most
    config.E = 4    # number of in-context examples of the new distribution, all_data's top stories of distinct rewards

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen3.5-4b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = None

    return config
