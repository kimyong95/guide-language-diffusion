from config.bo import get_config as bo_config


def get_config():
    config = bo_config()
    config.run_name = "bo-gumbel"
    del config.N
    config.L = 100
    config.E = 3
    config.B = 10
    config.K = 10
    config.M = config.get_ref("B") * config.get_ref("K")
    del config.bo.num_candidates
    config.bo.noise_variance = 1e-6
    config.bo.kappa = 2.0
    return config
