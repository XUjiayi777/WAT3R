# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

import numpy as np
import torch

from typing import Optional
from torch.utils.data import DistributedSampler, Sampler

class BatchedRandomSampler:
    """ Random sampling under a constraint: each sample in the batch has the same feature,
    which is chosen randomly from a known pool of 'features' for each batch.

    For instance, the 'feature' could be the image aspect-ratio.

    The index returned is a tuple (sample_idx, feat_idx).
    This sampler ensures that each series of `batch_size` indices has the same `feat_idx`.
    """

    def __init__(self, dataset, batch_size, pool_size, world_size=1, rank=0, drop_last=True, frame_num_list=None):
        self.batch_size = batch_size
        self.pool_size = pool_size

        self.len_dataset = N = len(dataset)
        self.total_size = round_by(N, batch_size*world_size) if drop_last else N
        assert world_size == 1 or drop_last, 'must drop the last batch in distributed mode'

        self.world_size = world_size
        self.rank = rank
        self.epoch = None

        self.frame_num_list = frame_num_list

    def __len__(self):
        return self.total_size // self.world_size

    def set_epoch(self, epoch, base_seed=777):
        self.epoch = epoch
        self.base_seed = base_seed

    def __iter__(self):
        if self.epoch is None:
            assert self.world_size == 1 and self.rank == 0, 'use set_epoch() if distributed mode is used'
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
        else:
            seed = self.epoch + self.base_seed
        rng = np.random.default_rng(seed=seed)

        sample_idxs = np.arange(self.total_size)
        rng.shuffle(sample_idxs)

        n_batches = (self.total_size+self.batch_size-1) // self.batch_size
        feat_idxs = rng.integers(self.pool_size, size=n_batches)
        feat_idxs = np.broadcast_to(feat_idxs[:, None], (n_batches, self.batch_size))
        feat_idxs = feat_idxs.ravel()[:self.total_size]

        if self.frame_num_list is not None:
            frame_nums = rng.choice(self.frame_num_list, size=n_batches)
            frame_nums = np.broadcast_to(frame_nums[:, None], (n_batches, self.batch_size))
            frame_nums = frame_nums.ravel()[:self.total_size]

            idxs = np.c_[sample_idxs, feat_idxs, frame_nums]
        else:
            idxs = np.c_[sample_idxs, feat_idxs]

        size_per_proc = self.batch_size * ((self.total_size + self.world_size *
                                           self.batch_size-1) // (self.world_size * self.batch_size))
        idxs = idxs[self.rank*size_per_proc: (self.rank+1)*size_per_proc]

        yield from (tuple(idx) for idx in idxs)

def round_by(total, multiple, up=False):
    if up:
        total = total + multiple-1
    return (total//multiple) * multiple


class DynamicBatchSampler(Sampler):
    """
    A custom batch sampler that dynamically adjusts batch size, aspect ratio, and image number
    for each sample. Batches within a sample share the same aspect ratio and image number.
    """
    def __init__(self,
                 sampler,
                 resolution_num,
                 image_num_range,
                 epoch=0,
                 seed=42,
                 rank=0,
                 max_img_per_gpu=48):
        """
        Initializes the dynamic batch sampler.

        Args:
            sampler: Instance of DynamicDistributedSampler.
            aspect_ratio_range: List containing [min_aspect_ratio, max_aspect_ratio].
            image_num_range: List containing [min_images, max_images] per sample.
            epoch: Current epoch number.
            seed: Random seed for reproducibility.
            max_img_per_gpu: Maximum number of images to fit in GPU memory.
        """
        self.sampler = sampler
        self.resolution_num = resolution_num
        self.image_num_range = image_num_range

        self.image_num_weights = {num_images: 1.0 for num_images in range(image_num_range[0], image_num_range[1]+1)}

        self.possible_nums = np.array([n for n in self.image_num_weights.keys()
                                       if self.image_num_range[0] <= n <= self.image_num_range[1]])

        weights = [self.image_num_weights[n] for n in self.possible_nums]
        self.normalized_weights = np.array(weights) / sum(weights)

        self.max_img_per_gpu = max_img_per_gpu

        self.rank = rank

        self.set_epoch(epoch + seed)


    def set_epoch(self, epoch, base_seed=777):
        """
        Sets the epoch for this sampler, affecting the random sequence.

        Args:
            epoch: The epoch number.
        """
        self.epoch = epoch
        self.rng_rank = np.random.default_rng(epoch * 100 + base_seed + self.rank)
        self.rng = np.random.default_rng(epoch * 100 + base_seed)

    def __iter__(self):
        """
        Yields batches of samples with synchronized dynamic parameters.

        Returns:
            Iterator yielding batches of indices with associated parameters.
        """
        sampler_iterator = iter(self.sampler)

        while True:
            try:
                random_image_num = int(self.rng.choice(self.possible_nums, p=self.normalized_weights))
                resolution_idx = self.rng_rank.choice(self.resolution_num)

                self.sampler.update_parameters(
                    resolution_idx=resolution_idx,
                    image_num=random_image_num
                )

                batch_size = self.max_img_per_gpu / random_image_num
                batch_size = np.floor(batch_size).astype(int)
                batch_size = max(1, batch_size)

                current_batch = []
                for _ in range(batch_size):
                    try:
                        item = next(sampler_iterator)
                        current_batch.append(item)
                    except StopIteration:
                        break

                if not current_batch:
                    break

                yield current_batch

            except StopIteration:
                break

    def __len__(self):
        return len(self.sampler) // self.image_num_range[0]


class DynamicDistributedSampler(DistributedSampler):
    """
    Extends PyTorch's DistributedSampler to include dynamic aspect_ratio and image_num
    parameters, which can be passed into the dataset's __getitem__ method.
    """
    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
    ):
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last
        )

        self.resolution_idx = None
        self.image_num = None

    def __iter__(self):
        """
        Yields a sequence of (index, image_num, aspect_ratio).
        Relies on the parent class's logic for shuffling/distributing
        the indices across replicas, then attaches extra parameters.
        """
        indices_iter = super().__iter__()

        for idx in indices_iter:
            yield (idx, self.resolution_idx, self.image_num)

    def update_parameters(self, resolution_idx, image_num):
        """
        Updates dynamic parameters for each new epoch or iteration.

        Args:
            aspect_ratio: The aspect ratio to set.
            image_num: The number of images to set.
        """
        self.resolution_idx = resolution_idx
        self.image_num = image_num
