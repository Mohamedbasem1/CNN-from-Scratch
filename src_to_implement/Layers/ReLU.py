"""
ReLU (Rectified Linear Unit) activation layer.
"""
import numpy as np
from .Base import BaseLayer


class ReLU(BaseLayer):
    """
    ReLU activation function: f(x) = max(0, x)
    """
    
    def __init__(self):
        """Initialize ReLU layer."""
        super().__init__()
        self.trainable = False
        self._input_tensor = None
    
    def forward(self, input_tensor):
        """
        Forward pass: apply ReLU activation.
        
        Args:
            input_tensor: Input tensor
            
        Returns:
            Output tensor with ReLU applied
        """
        self._input_tensor = input_tensor
        return np.maximum(0, input_tensor)
    
    def backward(self, error_tensor):
        """
        Backward pass: compute gradient of ReLU.
        
        The derivative of ReLU is:
        - 1 if input > 0
        - 0 if input <= 0
        
        Args:
            error_tensor: Error from next layer
            
        Returns:
            Error for previous layer
        """
        # Create mask where input > 0
        mask = self._input_tensor > 0
        
        # Multiply error by mask
        return error_tensor * mask
