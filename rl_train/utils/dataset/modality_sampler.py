"""
ModalitySampler: ensures each batch contains only one modality (text or image).

This is a Sampler[int] (yields individual indices) designed to work with
PyTorch DataLoader's automatic batching. It arranges indices so that
consecutive `batch_size` indices always come from the same modality.

Usage via YAML config:
    data:
      sampler:
        class_path: rl_train.utils.dataset.modality_sampler
        class_name: ModalitySampler
      dataloader_num_workers: 0
"""

import random
from collections.abc import Sized

from omegaconf import DictConfig
from torch.utils.data import Sampler

from verl.experimental.dataset.sampler import AbstractSampler


class ModalitySampler(AbstractSampler):
    """
    Sampler that groups indices by modality (image vs text) and yields them
    in blocks of batch_size so each DataLoader batch has uniform modality.

    Args:
        data_source: SAGE_RLDataset or RLHFDataset instance with .dataframe
        data_config: OmegaConf data config (needs train_batch_size, image_key, seed)
    """

    def __init__(self, data_source: Sized, data_config: DictConfig):
        self.data_source = data_source
        self.data_config = data_config
        self.batch_size = data_config.get("gen_batch_size", data_config.train_batch_size)
        self.image_key = data_config.get("image_key", "images")
        self.seed = data_config.get("seed", 42)
        self.epoch = 0

        # Bucket indices by modality
        self.idx_image = []
        self.idx_text = []

        dataframe = data_source.dataframe
        for i in range(len(dataframe)):
            img_val = dataframe[i].get(self.image_key)
            if img_val:
                self.idx_image.append(i)
            else:
                self.idx_text.append(i)

        print(f"[ModalitySampler] image: {len(self.idx_image)}, text: {len(self.idx_text)}, "
              f"batch_size: {self.batch_size}")

        self._ordered_indices = self._build_indices()

    def _build_indices(self):
        """Build index sequence: modality-grouped blocks of batch_size, then interleaved."""
        rng = random.Random(self.seed + self.epoch)

        idx_image = list(self.idx_image)
        idx_text = list(self.idx_text)
        rng.shuffle(idx_image)
        rng.shuffle(idx_text)

        # Split into full batches
        image_batches = [
            idx_image[i:i + self.batch_size]
            for i in range(0, len(idx_image), self.batch_size)
            if len(idx_image[i:i + self.batch_size]) == self.batch_size
        ]
        text_batches = [
            idx_text[i:i + self.batch_size]
            for i in range(0, len(idx_text), self.batch_size)
            if len(idx_text[i:i + self.batch_size]) == self.batch_size
        ]

        # Shuffle the order of batches
        all_batches = image_batches + text_batches
        rng.shuffle(all_batches)

        # Flatten: each batch_size block is same modality
        ordered = []
        for batch in all_batches:
            ordered.extend(batch)

        return ordered

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self._ordered_indices = self._build_indices()

    def __iter__(self):
        return iter(self._ordered_indices)

    def __len__(self):
        return len(self._ordered_indices)
