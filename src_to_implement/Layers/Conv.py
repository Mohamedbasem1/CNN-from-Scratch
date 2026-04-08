"""
Convolutional Layer implementation for 1D and 2D convolutions.
"""
import numpy as np
from .Base import BaseLayer
from scipy import signal


class Conv(BaseLayer):
    """
    Convolutional layer supporting 1D and 2D convolutions with stride.
    """
    
    def __init__(self, stride_shape, convolution_shape, num_kernels):
        """
        Initialize convolutional layer.
        
        Args:
            stride_shape: Stride for spatial dimensions (int or tuple)
            convolution_shape: Shape of convolution kernel (channels, height, width) or (channels, width)
            num_kernels: Number of output feature maps
        """
        super().__init__()
        self.trainable = True
        
        # Store parameters
        if isinstance(stride_shape, int):
            self.stride_shape = (stride_shape,)
        else:
            self.stride_shape = stride_shape
            
        self.convolution_shape = convolution_shape
        self.num_kernels = num_kernels
        
        # Determine if 1D or 2D convolution
        if len(convolution_shape) == 2:
            self.is_1d = True
            self.num_channels = convolution_shape[0]
        else:
            self.is_1d = False
            self.num_channels = convolution_shape[0]
        
        # Initialize weights and bias randomly
        self.weights = np.random.uniform(0, 1, (num_kernels, *convolution_shape))
        self.bias = np.random.uniform(0, 1, num_kernels)
        
        # Store for backward pass
        self._input_tensor = None
        self.gradient_weights = None
        self.gradient_bias = None
        
        # Optimizer
        self._optimizer = None
        self._bias_optimizer = None
    
    @property
    def optimizer(self):
        return self._optimizer
    
    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer
        # Create a copy for bias
        import copy
        self._bias_optimizer = copy.deepcopy(optimizer)
    
    def initialize(self, weights_initializer, bias_initializer):
        """
        Initialize weights and bias.
        
        Args:
            weights_initializer: Initializer for weights
            bias_initializer: Initializer for bias
        """
        # Calculate fan_in and fan_out
        fan_in = np.prod(self.convolution_shape)
        fan_out = np.prod(self.convolution_shape[1:]) * self.num_kernels
        
        self.weights = weights_initializer.initialize(
            self.weights.shape,
            fan_in,
            fan_out
        )
        
        self.bias = bias_initializer.initialize(
            self.bias.shape,
            fan_in,
            fan_out
        )
    
    def forward(self, input_tensor):
        """
        Forward pass: apply convolution.
        
        Args:
            input_tensor: Input of shape (batch, channels, height, width) or (batch, channels, width)
            
        Returns:
            Output after convolution
        """
        self._input_tensor = input_tensor
        batch_size = input_tensor.shape[0]
        
        if self.is_1d:
            # 1D convolution
            input_width = input_tensor.shape[2]
            
            # With same padding, output has same spatial size, then we subsample
            output_width = (input_width + self.stride_shape[0] - 1) // self.stride_shape[0]
            
            output = np.zeros((batch_size, self.num_kernels, output_width))
            
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    # Correlate across all input channels
                    conv_result = np.zeros(input_width)
                    for c in range(self.num_channels):
                        conv_result += signal.correlate(input_tensor[b, c, :], 
                                                       self.weights[k, c, :], 
                                                       mode='same')
                    
                    # Apply stride by subsampling
                    output[b, k, :] = conv_result[::self.stride_shape[0]][:output_width] + self.bias[k]
        else:
            # 2D convolution
            input_height = input_tensor.shape[2]
            input_width = input_tensor.shape[3]
            
            # With same padding, output has same spatial size before stride
            # After stride, dimensions are divided by stride
            output_height = (input_height + self.stride_shape[0] - 1) // self.stride_shape[0]
            output_width = (input_width + self.stride_shape[1] - 1) // self.stride_shape[1]
            
            output = np.zeros((batch_size, self.num_kernels, output_height, output_width))
            
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    # Initialize accumulator for this kernel
                    conv_result = np.zeros((input_height, input_width))
                    
                    # Sum over all input channels (valid correlation in channel dimension)
                    for c in range(self.num_channels):
                        # Correlate (not convolve) with same padding
                        conv_result += signal.correlate(input_tensor[b, c, :, :], 
                                                       self.weights[k, c, :, :], 
                                                       mode='same')
                    
                    # Apply stride by subsampling
                    output[b, k, :, :] = conv_result[::self.stride_shape[0], ::self.stride_shape[1]][:output_height, :output_width]
                    
                    # Add bias
                    output[b, k, :, :] += self.bias[k]
        
        return output
    
    def backward(self, error_tensor):
        """
        Backward pass: compute gradients and propagate error.
        
        Args:
            error_tensor: Error from next layer
            
        Returns:
            Error for previous layer
        """
        batch_size = self._input_tensor.shape[0]
        
        # Initialize gradient tensors
        self.gradient_weights = np.zeros_like(self.weights)
        self.gradient_bias = np.zeros_like(self.bias)
        
        if self.is_1d:
            # 1D backward pass
            input_width = self._input_tensor.shape[2]
            error_prev = np.zeros_like(self._input_tensor)
            
            # Upsample error if stride > 1
            if self.stride_shape[0] > 1:
                upsampled_error = np.zeros((batch_size, self.num_kernels, input_width))
                for b in range(batch_size):
                    for k in range(self.num_kernels):
                        upsampled_error[b, k, ::self.stride_shape[0]][:error_tensor.shape[2]] = error_tensor[b, k, :]
                error_tensor_upsampled = upsampled_error
            else:
                error_tensor_upsampled = error_tensor
            
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    # Gradient w.r.t. bias
                    self.gradient_bias[k] += np.sum(error_tensor[b, k, :])
                    
                    for c in range(self.num_channels):
                        # Gradient w.r.t. weights
                        self.gradient_weights[k, c, :] += signal.correlate(
                            self._input_tensor[b, c, :],
                            error_tensor_upsampled[b, k, :],
                            mode='same'
                        )[:self.convolution_shape[1]]
                        
                        # Error for previous layer
                        error_prev[b, c, :] += signal.convolve(
                            error_tensor_upsampled[b, k, :],
                            self.weights[k, c, :],
                            mode='same'
                        )
        else:
            # 2D backward pass
            input_height = self._input_tensor.shape[2]
            input_width = self._input_tensor.shape[3]
            error_prev = np.zeros_like(self._input_tensor)
            
            # Upsample error if stride > 1
            if self.stride_shape[0] > 1 or self.stride_shape[1] > 1:
                upsampled_error = np.zeros((batch_size, self.num_kernels, input_height, input_width))
                for b in range(batch_size):
                    for k in range(self.num_kernels):
                        upsampled_error[b, k, ::self.stride_shape[0], ::self.stride_shape[1]][:error_tensor.shape[2], :error_tensor.shape[3]] = error_tensor[b, k, :, :]
                error_tensor_upsampled = upsampled_error
            else:
                error_tensor_upsampled = error_tensor
            
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    # Gradient w.r.t. bias (sum over all spatial locations)
                    self.gradient_bias[k] += np.sum(error_tensor[b, k, :, :])
                    
                    for c in range(self.num_channels):
                        # Gradient w.r.t. weights
                        grad_w = signal.correlate(
                            self._input_tensor[b, c, :, :],
                            error_tensor_upsampled[b, k, :, :],
                            mode='same'
                        )
                        # Extract the center part matching kernel size
                        h_start = (grad_w.shape[0] - self.convolution_shape[1]) // 2
                        w_start = (grad_w.shape[1] - self.convolution_shape[2]) // 2
                        self.gradient_weights[k, c, :, :] += grad_w[
                            h_start:h_start + self.convolution_shape[1],
                            w_start:w_start + self.convolution_shape[2]
                        ]
                        
                        # Error for previous layer (full convolution with flipped kernel)
                        error_prev[b, c, :, :] += signal.convolve(
                            error_tensor_upsampled[b, k, :, :],
                            self.weights[k, c, :, :],
                            mode='same'
                        )
        
        # Update weights if optimizer is set
        if self._optimizer is not None:
            self.weights = self._optimizer.calculate_update(self.weights, self.gradient_weights)
        
        if self._bias_optimizer is not None:
            self.bias = self._bias_optimizer.calculate_update(self.bias, self.gradient_bias)
        
        return error_prev
