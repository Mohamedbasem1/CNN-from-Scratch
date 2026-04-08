"""
Fully Connected (Dense) Layer implementation.
"""
import numpy as np
from .Base import BaseLayer


class FullyConnected(BaseLayer):
    """
    Fully connected layer that performs linear transformation: y = Wx + b
    
    The bias is appended to the weight matrix for efficient computation.
    """
    
    def __init__(self, input_size, output_size):
        """
        Initialize the fully connected layer.
        
        Args:
            input_size: Number of input features
            output_size: Number of output features
        """
        super().__init__()
        self.trainable = True
        self.input_size = input_size
        self.output_size = output_size
        
        # Initialize weights randomly (will be properly initialized later)
        # Shape: (input_size + 1, output_size) to include bias
        self.weights = np.random.uniform(0, 1, (input_size + 1, output_size))
        
        # Store input for backward pass
        self._input_tensor = None
        
        # Gradients
        self.gradient_weights = None
        
        # Optimizer (will be set externally)
        self._optimizer = None
    
    @property
    def optimizer(self):
        return self._optimizer
    
    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer
    
    def initialize(self, weights_initializer, bias_initializer):
        """
        Initialize weights and bias using provided initializers.
        
        Args:
            weights_initializer: Initializer for weights
            bias_initializer: Initializer for bias
        """
        # Initialize weights (without bias)
        self.weights[:self.input_size, :] = weights_initializer.initialize(
            (self.input_size, self.output_size),
            self.input_size,
            self.output_size
        )
        
        # Initialize bias (last row)
        self.weights[self.input_size, :] = bias_initializer.initialize(
            (self.output_size,),
            self.input_size,
            self.output_size
        )
    
    def forward(self, input_tensor):
        """
        Forward pass: compute y = Wx + b
        
        Args:
            input_tensor: Input of shape (batch_size, input_size)
            
        Returns:
            Output of shape (batch_size, output_size)
        """
        # Append bias column (ones) to input
        batch_size = input_tensor.shape[0]
        ones = np.ones((batch_size, 1))
        self._input_tensor = np.concatenate([input_tensor, ones], axis=1)
        
        # Compute output
        output = np.dot(self._input_tensor, self.weights)
        
        return output
    
    def backward(self, error_tensor):
        """
        Backward pass: compute gradients and propagate error.
        
        Args:
            error_tensor: Error from next layer of shape (batch_size, output_size)
            
        Returns:
            Error for previous layer of shape (batch_size, input_size)
        """
        # Compute gradient w.r.t. weights
        self.gradient_weights = np.dot(self._input_tensor.T, error_tensor)
        
        # Compute error for previous layer
        error_prev = np.dot(error_tensor, self.weights.T)
        
        # Remove bias column from error
        error_prev = error_prev[:, :self.input_size]
        
        # Update weights if optimizer is set
        if self._optimizer is not None:
            self.weights = self._optimizer.calculate_update(self.weights, self.gradient_weights)
        
        return error_prev
    
    @property
    def gradient_bias(self):
        """Return gradient w.r.t. bias (last row of gradient_weights)."""
        return self.gradient_weights[self.input_size, :]
