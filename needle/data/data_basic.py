"""Base dataset and dataloader abstractions."""
import numpy as np
from ..autograd import Tensor
from typing import Iterator, Optional, List, Sized, Union, Iterable, Any


class Dataset:
    """Abstract base class for datasets.

    Subclasses must implement __getitem__ and __len__.
    """

    def __init__(self, transforms: Optional[List] = None):
        self.transforms = transforms

    def __getitem__(self, index) -> object:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def apply_transforms(self, x):
        if self.transforms is not None:
            for tform in self.transforms:
                x = tform(x)
        return x


class DataLoader:
    """Combines a Dataset with batching and optional shuffling.

    Args:
        dataset: Dataset to load from.
        batch_size: Number of samples per batch.
        shuffle: If True, reshuffle indices at the start of each epoch.
    """

    dataset: Dataset
    batch_size: Optional[int]

    def __init__(
        self,
        dataset: Dataset,
        batch_size: Optional[int] = 1,
        shuffle: bool = False,
    ):
        self.dataset = dataset
        self.shuffle = shuffle
        self.batch_size = batch_size
        if not self.shuffle:
            self.ordering = np.array_split(
                np.arange(len(dataset)),
                range(batch_size, len(dataset), batch_size),
            )

    def __iter__(self):
        if self.shuffle:
            indices = np.random.permutation(len(self.dataset))
            self.ordering = np.array_split(
                indices, range(self.batch_size, len(self.dataset), self.batch_size)
            )
        self._idx = 0
        return self

    def __next__(self):
        if self._idx >= len(self.ordering):
            raise StopIteration
        batch_indices = self.ordering[self._idx]
        self._idx += 1
        samples = self.dataset[batch_indices]
        return tuple(Tensor(x) for x in samples)
