"""Image data augmentation transforms."""
import numpy as np


class Transform:
    def __call__(self, x):
        raise NotImplementedError


class RandomFlipHorizontal(Transform):
    """Randomly flip an image horizontally with probability p.

    Args:
        p: Probability of flipping. Default 0.5.
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
        Args:
            img: H x W x C ndarray.
        Returns:
            H x W x C ndarray, flipped with probability self.p.
        """
        if np.random.rand() < self.p:
            return img[:, ::-1, :]
        return img


class RandomCrop(Transform):
    """Zero-pad and then randomly crop an image back to its original size.

    Args:
        padding: Number of pixels to pad on each side before cropping.
    """

    def __init__(self, padding: int = 3):
        self.padding = padding

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
        Args:
            img: H x W x C ndarray.
        Returns:
            H x W x C ndarray, randomly cropped after padding.
        """
        shift_x, shift_y = np.random.randint(
            low=-self.padding, high=self.padding + 1, size=2
        )
        H, W, C = img.shape
        padded = np.pad(
            img,
            ((self.padding, self.padding), (self.padding, self.padding), (0, 0)),
        )
        x0 = self.padding + shift_x
        y0 = self.padding + shift_y
        return padded[x0 : x0 + H, y0 : y0 + W, :]
