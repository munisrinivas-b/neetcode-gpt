import numpy as np
from numpy.typing import NDArray


class Solution:
    
    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: 1 / (1 + e^(-z))
        # return np.round(your_answer, 5)
        den = 1 + np.exp(-z)
        num = 1
        return np.round(num/den , 5)


    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: max(0, z) element-wise

        # if its negative return 0
        z_lst = z.tolist()
        res = []
        for ele in z_lst:
            res.append(max(0., ele))
        return np.asarray(res)
        
