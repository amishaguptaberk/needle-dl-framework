"""Generic ndarray-backed dataset."""
from ..data_basic import Dataset


class NDArrayDataset(Dataset):
    """Wraps one or more ndarray arrays into a Dataset.

    Each item is a tuple of one slice per array, indexed along axis 0.
    """

    def __init__(self, *arrays):
        self.arrays = arrays

    def __len__(self) -> int:
        return self.arrays[0].shape[0]

    def __getitem__(self, i) -> object:
        return tuple([a[i] for a in self.arrays])
