import itertools
import math
import random

import torch
from torch.utils.data import DataLoader, Dataset


class SubsampleDataset(Dataset):

    def __init__(self, all_data, N, m=None, k=None, base_seed=0):
        # N_all : items in all_data                     (N == -1 → one pass over the dataset, N = N_all*k)
        # N     : items in data, one epoch across all GPUs
        # m     : unique items sampled per epoch        (give exactly one of m, k; N = m*k fixes the other)
        # k     : repetitions per item per epoch

        assert (m is None) != (k is None), "give exactly one of m and k; N = m*k fixes the other"
        assert N != -1 or k is not None, "one pass over the dataset is sized by k, not m"

        self.all_data = all_data
        self.N_all = len(self.all_data)
        self.base_seed = base_seed
        self.N = N if N != -1 else self.N_all * k
        self.m = m if m is not None else self.N // k
        self.k = k if k is not None else self.N // self.m

        assert self.m * self.k == self.N, f"N ({self.N}) must equal m ({self.m}) * k ({self.k})"
        assert self.m <= self.N_all, f"m ({self.m}) must not exceed the dataset size ({self.N_all})"

        self.subsample(0)

    def subsample(self, epoch: int):
        rng = random.Random(self.base_seed + epoch)
        chosen = sorted(rng.sample(range(self.N_all), self.m))
        self.data = [self.all_data[idx] for idx in chosen for _ in range(self.k)]

    def __len__(self): return self.N
    def __getitem__(self, i): return self.data[i]


class DistributedDataloader(DataLoader):
    """Iterates only this process's block of the dataset: the contiguous run between the
    i/num_processes and (i+1)/num_processes marks. Sizes differ by at most one -- 5 items over 4
    processes is [1,1,1,2] -- and the blocks tile the dataset with nothing duplicated and nothing
    dropped, since one block's end is the next one's start by construction.

    Contiguous rather than strided, so neighbours in the dataset stay together: the k copies
    SubsampleDataset lays down adjacently land on one process unless a block boundary happens to
    fall inside them, and there are only num_processes-1 boundaries to fall.

    It shards by itself, so it must never be passed through accelerator.prepare -- that would
    shard the shard, and prepare's even_batches padding would duplicate samples on top.

    Blocks differ in size, so the number of batches differs across processes. That is safe only
    while no collective runs inside the loop.
    """

    def __init__(self, dataset, num_processes, process_index, batch_size, **kwargs):
        """
        Args:
            dataset: map-style dataset, given whole and sharded here
            num_processes (int): processes to split it across
            process_index (int): this process
            batch_size (int): upper bound, capped at this process's block
        """
        N = len(dataset)
        assert N >= num_processes, f"N ({N}) must be >= processes ({num_processes}), otherwise some process would get nothing"
        sampler = range(process_index * N // num_processes, (process_index + 1) * N // num_processes)
        super().__init__(dataset, batch_size=min(batch_size, len(sampler)), sampler=sampler, **kwargs)


class LoraMixin:

    def setup_lora_and_optimizer(self):
        # Imported here as the pixi environment has neither, and only LoRA training needs them.
        from accelerate.utils import broadcast
        from peft import LoraConfig, get_peft_model

        self.lora_config = LoraConfig(
            r=self.config.lora.r,
            lora_alpha=self.config.lora.lora_alpha,
            target_modules=self.config.lora.target_modules,
        )
        self.pipeline.model = get_peft_model(self.pipeline.model, self.lora_config)

        if self.config.train.gradient_checkpointing:
            self.pipeline.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.pipeline.model.enable_input_require_grads()

        self.trainable_parameters = list(filter(lambda p: p.requires_grad, self.pipeline.model.parameters()))
        broadcast([parameter.data for parameter in self.trainable_parameters])
        self.optimizer = torch.optim.AdamW(self.trainable_parameters, lr=self.config.train.learning_rate)
        self.optimizer = self.accelerator.prepare(self.optimizer)


class CombinationIter:
    """The E-combinations of the stories added so far with pairwise distinct rewards, handed out best first, each at
    most once over the object's life.

    The stories are ranked by reward, highest first, ties in the order they were added. A combination holds E stories
    of strictly decreasing reward in rank order, and the combinations come in lexicographic order of their ranks: the
    first is the highest-ranked story, then the highest-ranked story of a lower reward, and so on down to E stories;
    each next one moves the last story that can still move to its next lower-ranked option. So the best story stays in
    every combination until all combinations with it are used, then the second best leads, and so on. Two stories of
    the same reward are never in one combination, but each can be in different ones.

    take hands out the next unused combinations in this order and marks them used, so no combination is handed out
    twice, even as add grows the stories and changes their ranking.

    Attributes:
        E: int, stories per combination
        data: dict of str to float, each distinct story added and its reward, in the order added
        used: set of frozenset of str, the stories of each combination handed out
    """

    def __init__(self, E: int):
        """
        Args:
            E: int, stories per combination
        """
        self.E, self.data, self.used = E, {}, set()

    def add(self, responses, rewards):
        """Adds each response's story, the response stripped, with its reward, skipping non-finite rewards and stories
        already added.

        Args:
            responses: list (M) of str
            rewards: (M,) float, each response's reward
        """
        for response, reward in zip(responses, rewards):
            if math.isfinite(reward):
                self.data.setdefault(response.strip(), float(reward))

    def take(self, N: int) -> list[tuple[str, ...]]:
        """The next N unused combinations, fewer when fewer remain, each marked used.

        Args:
            N: int, combinations to hand out

        Returns:
            list of tuple of E str, each combination's stories from the highest reward to the lowest
        """
        return list(itertools.islice(self._unused(), N))

    def _unused(self):
        """Yields the unused combinations in order, marking each used as it is yielded."""
        ranked = sorted(self.data, key=self.data.get, reverse=True)

        def extend(combination, start):
            if len(combination) == self.E:
                yield combination
                return
            for k in range(start, len(ranked)):
                if not combination or self.data[ranked[k]] < self.data[combination[-1]]:
                    yield from extend(combination + (ranked[k],), k + 1)

        for combination in extend((), 0):
            if frozenset(combination) not in self.used:
                self.used.add(frozenset(combination))
                yield combination