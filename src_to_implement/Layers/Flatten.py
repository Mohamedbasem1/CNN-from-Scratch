"""
Flatten layer to convert multi-dimensional tensors to 2D.
"""
import numpy as np
from .Base import BaseLayer


class Flatten(BaseLayer):
    """
    Flatten layer that reshapes input from (batch, ...) to (batch, features).
    """
    
    def __init__(self):
        """Initialize Flatten layer."""
        super().__init__()
        self.trainable = False
        self._input_shape = None
    
    def forward(self, input_tensor):
        """
        Forward pass: flatten all dimensions except batch.
        
        Args:
            input_tensor: Input of shape (batch_size, ...)
            
        Returns:
            Flattened output of shape (batch_size, num_features)
        """
        self._input_shape = input_tensor.shape
        batch_size = input_tensor.shape[0]
        
        # Flatten all dimensions except batch
        return input_tensor.reshape(batch_size, -1)
    
    def backward(self, error_tensor):
        """
        Backward pass: reshape error back to original input shape.
        
        Args:
            error_tensor: Error from next layer of shape (batch_size, num_features)
            
        Returns:
            Error reshaped to original input shape
        """
        return error_tensor.reshape(self._input_shape)
