import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)

        y_pred_clip = np.clip(y_pred, a_min=1e-7, a_max=1-1e-7)
        N = y_true.shape[0]
        sop = 0.0

        for y_i, p_i in zip(y_true, y_pred_clip):
            sop += (y_i * np.log(p_i) + (1-y_i) * np.log(1-p_i))
       
        return round(-(1/N )*sop, 4)

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        y_pred_clip = np.clip(y_pred, a_min=1e-7, a_max=1-1e-7)
        N = y_true.shape[0]
        sop = 0.0

        for y_i, p_i in zip(y_true, y_pred_clip):
            sop += (y_i @ np.log(p_i).T)

        return round(-(1/N )*sop, 4)
