"""Searches config.task.name's programs toward a higher reward by trainer/scs.py's sequential conditioned sampling with
config.model.name inside SGLang, no training, conditioning each step on the best responses of the latest step instead
of random ones.

The in-context examples are those of the config.E highest rewards among the dataset's distinct responses, so every one
of a step's config.M responses has the same prompt. Sampling is under RAW_SAMPLING_PARAMS: temperature 1, without
top-k, top-p, min-p or penalties.

Each step logs every reward and response to wandb, -inf and "" included.

Usage: CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=. python trainer/best-of-n.py --config config/best-of-n.py
"""

import sys

from absl import flags
from ml_collections import config_flags

from trainer.scs import Trainer as SCSTrainer

FLAGS = flags.FLAGS
RAW_SAMPLING_PARAMS = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}


class Trainer(SCSTrainer):

    def setup_pipeline(self, **kwargs):
        """trainer/scs.py's pipeline, sampling under RAW_SAMPLING_PARAMS."""
        super().setup_pipeline(**kwargs)
        self.pipeline.sampling_params = RAW_SAMPLING_PARAMS

    def select_in_contexts(self, dataset: list) -> list:
        """The dataset's in-context examples: those of the config.E highest rewards among distinct stripped responses,
        highest first, each response's highest-rewarded copy. An earlier example comes first on ties.

        Args:
            dataset: list (D) of (str, float), the responses with their rewards, nonempty

        Returns:
            list (at most config.E) of (str, float)
        """
        ranked = {}
        for response, reward in sorted(dataset, key=lambda item: item[1], reverse=True):
            ranked.setdefault(response.strip(), (response, reward))
        return list(ranked.values())[:self.config.E]


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/best-of-n.py", "Sequential conditioned sampling on the best responses configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()
