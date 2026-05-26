"""MNIST dataset loader from raw IDX-format gzip files."""
from typing import List, Optional
from ..data_basic import Dataset
import numpy as np
import gzip
import struct


class MNISTDataset(Dataset):
    """Loads MNIST images and labels from the original gzip files.

    Downloads available at: http://yann.lecun.com/exdb/mnist/

    Args:
        image_filename: Path to the images gzip file (e.g., train-images-idx3-ubyte.gz).
        label_filename: Path to the labels gzip file (e.g., train-labels-idx1-ubyte.gz).
        transforms: Optional list of image transforms to apply at load time.
    """

    def __init__(
        self,
        image_filename: str,
        label_filename: str,
        transforms: Optional[List] = None,
    ):
        with gzip.open(image_filename, "rb") as f:
            magic, n, h, w = struct.unpack(">4I", f.read(16))
            self.images = (
                np.frombuffer(f.read(), dtype=np.uint8)
                .reshape(n, h, w, 1)
                .astype(np.float32)
                / 255.0
            )
        with gzip.open(label_filename, "rb") as f:
            magic, n = struct.unpack(">2I", f.read(8))
            self.labels = np.frombuffer(f.read(), dtype=np.uint8)
        self.transforms = transforms

    def __getitem__(self, index: int) -> tuple:
        """Return (image, label) at the given index.

        image shape: (H, W, C) — for MNIST this is (28, 28, 1).
        label shape: scalar int.
        """
        img = self.images[index]
        label = self.labels[index]
        if self.transforms:
            for t in self.transforms:
                img = t(img)
        return img, label

    def __len__(self) -> int:
        return len(self.labels)
