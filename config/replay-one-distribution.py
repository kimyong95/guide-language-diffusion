import ml_collections

def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "replay-one-distribution"
    config.task = ml_collections.ConfigDict()
    config.task.name = "story"
    config.task.concurrency = 32

    config.L = 100  # number of steps
    config.M = 100  # number of new samples per step
    config.N = 5    # number of candidate prompts per step, the step's batch's next N combinations
    config.E = 3    # number of in-context examples per candidate prompt, one E-combination of the step's batch each
    config.p_ratio_normalize = "snis"
    config.base_mode = "current"  # "current": the step's batch as p_base and dataset; "previous": the previous step's batch

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen3.5-4b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = None

    return config
