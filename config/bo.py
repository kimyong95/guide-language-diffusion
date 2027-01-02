import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 0
    config.run_name = "bo"
    config.task = ml_collections.ConfigDict()
    config.task.name = "nonlinear-oscillator-2"

    config.L = 100  # total number of outer steps
    config.E = 3    # number of top distinct in-context examples per prompt
    config.B = 10   # samples per BO update
    config.K = 1    # BO updates per outer step
    config.M = config.get_ref("B") * config.get_ref("K")  # number of new samples per outer step
    config.max_steps = 100  # outer steps of recent_prompts retained in BO observations
    config.greedy = False   # greedy decoding (temperature=0.0) in group_generate; False uses default SAMPLING_PARAMS
    config.in_contexts_selection = "batch-best"  # "global-best" or "batch-best"
    config.system_prompts = ml_collections.FieldReference([
        "Apply decomposition as a divide-and-conquer strategy to break this complex problem down into simpler, more manageable parts. Aim to end up with sub-problems that can be understood and solved individually, breaking them down recursively if any part is still too complex. Then combine the individual sub-solutions into a complete solution.",
        "Apply pattern recognition and generalisation by looking for elements that repeat or share similarities across the problem and existing solutions. Bring those separate but similar parts together and generalise them into a single, common approach. Use this generalisation to make your solution both simpler and more powerful.",
        "Apply abstraction by expressing the core idea in this specific context while suppressing details that are irrelevant to it. Preserve only the information and structure that matter for solving the problem, and forget unnecessary noise and complexity. Reason about the problem through this simplified model to build a cleaner, stronger solution.",
        "Apply algorithmic thinking to formulate a sequence of clearly defined, unambiguous steps with clear start and end points. Build on logical rules to make decisions and stitch them together using sequence, selection, iteration, and state. Express the solution as a precise, repeatable procedure that executes actions cleanly to reach the goal.",
        None,
    ], field_type=object)  # list[str | None] of N strategy system prompts mixed by BO

    config.bo = ml_collections.ConfigDict()
    config.bo.sigma = 0.5              # fixed observation noise std on per-prompt batch top-1 indicators (variance = sigma^2)
    config.bo.H = 10                   # outer steps for observation precision to halve via sigma^2 * 2^(age / H) (None disables decay)
    config.bo.kappa_start = 2.0        # initial UCB exploration coefficient κ (annealed linearly to kappa_end)
    config.bo.kappa_end = 0.0          # final UCB exploration coefficient κ at the last outer step
    config.bo.num_candidates = 1024    # Sobol candidates on the unit sphere screened by optimize_acqf_discrete

    config.model = ml_collections.ConfigDict()
    config.model.name = "qwen4-35b-a3b"
    config.model.max_new_tokens = 8192
    config.model.enable_thinking = False
    config.model.reasoning_effort = "low"

    return config
