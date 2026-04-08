"""
Pooling Layer implementation for max pooling.
"""
import numpy as np
from .Base import BaseLayer


class Pooling(BaseLayer):
    """
    Max pooling layer for downsampling.
    """
    
    def __init__(self, stride_shape, pooling_shape):
        """
        Initialize pooling layer.
        
        Args:
            stride_shape: Stride for pooling (tuple)
            pooling_shape: Size of pooling window (tuple)
        """
        super().__init__()
        self.trainable = False
        
        if isinstance(stride_shape, int):
            self.stride_shape = (stride_shape, stride_shape)
        else:
            self.stride_shape = stride_shape
            
        if isinstance(pooling_shape, int):
            self.pooling_shape = (pooling_shape, pooling_shape)
        else:
            self.pooling_shape = pooling_shape
        
        self._input_tensor = None
        self._max_indices = None
    
    def forward(self, input_tensor):
        """
        Forward pass: apply max pooling.
        
        Args:
            input_tensor: Input of shape (batch, channels, height, width)
            
        Returns:
            Pooled output
        """
        self._input_tensor = input_tensor
        batch_size, channels, height, width = input_tensor.shape
        
        # Calculate output dimensions
        out_height = (height - self.pooling_shape[0]) // self.stride_shape[0] + 1
        out_width = (width - self.pooling_shape[1]) // self.stride_shape[1] + 1
        
        output = np.zeros((batch_size, channels, out_height, out_width))
        self._max_indices = np.zeros((batch_size, channels, out_height, out_width, 2), dtype=int)
        
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_height):
                    for j in range(out_width):
                        # Define pooling window
                        h_start = i * self.stride_shape[0]
                        h_end = h_start + self.pooling_shape[0]
                        w_start = j * self.stride_shape[1]
                        w_end = w_start + self.pooling_shape[1]
                        
                        # Extract window
                        window = input_tensor[b, c, h_start:h_end, w_start:w_end]
                        
                        # Find max value
                        output[b, c, i, j] = np.max(window)
                        
                        # Store index of max value for backward pass
                        max_idx = np.unravel_index(np.argmax(window), window.shape)
                        self._max_indices[b, c, i, j, 0] = h_start + max_idx[0]
                        self._max_indices[b, c, i, j, 1] = w_start + max_idx[1]
        
        return output
    
    def backward(self, error_tensor):
        """
        Backward pass: route error to max locations.
        
        Args:
            error_tensor: Error from next layer
            
        Returns:
            Error for previous layer
        """
        error_prev = np.zeros_like(self._input_tensor)
        batch_size, channels, out_height, out_width = error_tensor.shape
        
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_height):
                    for j in range(out_width):
                        # Get the position of max value
                        h_idx = self._max_indices[b, c, i, j, 0]
                        w_idx = self._max_indices[b, c, i, j, 1]
                        
                        # Route error to that position
                        error_prev[b, c, h_idx, w_idx] += error_tensor[b, c, i, j]
        
        return error_prev
