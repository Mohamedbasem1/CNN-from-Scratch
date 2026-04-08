"""
Weight initialization strategies for neural network layers.
"""
import numpy as np


class Constant:
    """Constant initialization - initializes all weights to a constant value."""
    
    def __init__(self, constant=0.1):
        self.constant = constant
    
    def initialize(self, shape, fan_in, fan_out):
        """
        Initialize weights with a constant value.
        
        Args:
            shape: Shape of the weight tensor
            fan_in: Number of input units
            fan_out: Number of output units
            
        Returns:
            Initialized weight tensor
        """
        return np.ones(shape) * self.constant


class UniformRandom:
    """Uniform random initialization - initializes weights uniformly between 0 and 1."""
    
    def initialize(self, shape, fan_in, fan_out):
        """
        Initialize weights with uniform random values in [0, 1].
        
        Args:
            shape: Shape of the weight tensor
            fan_in: Number of input units
            fan_out: Number of output units
            
        Returns:
            Initialized weight tensor
        """
        return np.random.uniform(0, 1, shape)


class Xavier:
    """
    Xavier/Glorot initialization.
    Weights are initialized from a normal distribution with mean 0 and 
    variance = 2 / (fan_in + fan_out)
    """
    
    def initialize(self, shape, fan_in, fan_out):
        """
        Initialize weights using Xavier initialization.
        
        Args:
            shape: Shape of the weight tensor
            fan_in: Number of input units
            fan_out: Number of output units
            
        Returns:
            Initialized weight tensor
        """
        sigma = np.sqrt(2.0 / (fan_in + fan_out))
        return np.random.normal(0, sigma, shape)


class He:
    """
    He initialization (for ReLU activations).
    Weights are initialized from a normal distribution with mean 0 and 
    variance = 2 / fan_in
    """
    
    def initialize(self, shape, fan_in, fan_out):
        """
        Initialize weights using He initialization.
        
        Args:
            shape: Shape of the weight tensor
            fan_in: Number of input units
            fan_out: Number of output units
            
        Returns:
            Initialized weight tensor
        """
        sigma = np.sqrt(2.0 / fan_in)
        return np.random.normal(0, sigma, shape)
