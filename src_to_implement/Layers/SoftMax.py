"""
SoftMax activation layer.
"""
import numpy as np
from .Base import BaseLayer


class SoftMax(BaseLayer):
    """
    SoftMax activation function for multi-class classification.
    
    Applies: softmax(x_i) = exp(x_i) / sum(exp(x_j))
    """
    
    def __init__(self):
        """Initialize SoftMax layer."""
        super().__init__()
        self.trainable = False
        self._output = None
    
    def forward(self, input_tensor):
        """
        Forward pass: apply softmax activation.
        
        Uses numerical stability trick: subtract max before exp.
        
        Args:
            input_tensor: Input of shape (batch_size, num_classes)
            
        Returns:
            Softmax probabilities of shape (batch_size, num_classes)
        """
        # Subtract max for numerical stability
        shifted_input = input_tensor - np.max(input_tensor, axis=1, keepdims=True)
        
        # Compute exp
        exp_values = np.exp(shifted_input)
        
        # Normalize
        self._output = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        
        return self._output
    
    def backward(self, error_tensor):
        """
        Backward pass: compute gradient of softmax.
        
        For softmax, the Jacobian is:
        J_ij = softmax_i * (delta_ij - softmax_j)
        
        Args:
            error_tensor: Error from next layer
            
        Returns:
            Error for previous layer
        """
        # Compute element-wise product
        error_prev = self._output * error_tensor
        
        # Subtract the sum along class dimension
        sum_error = np.sum(error_prev, axis=1, keepdims=True)
        error_prev = error_prev - self._output * sum_error
        
        return error_prev
