"""
Optimizer implementations for neural network training.
"""
import numpy as np


class Sgd:
    """
    Stochastic Gradient Descent optimizer.
    """
    
    def __init__(self, learning_rate):
        """
        Initialize SGD optimizer.
        
        Args:
            learning_rate: Learning rate for weight updates
        """
        self.learning_rate = learning_rate
    
    def calculate_update(self, weight_tensor, gradient_tensor):
        """
        Calculate weight update using SGD.
        
        Args:
            weight_tensor: Current weights
            gradient_tensor: Gradients
            
        Returns:
            Updated weights
        """
        return weight_tensor - self.learning_rate * gradient_tensor


class SgdWithMomentum:
    """
    SGD with momentum optimizer.
    """
    
    def __init__(self, learning_rate, momentum_rate):
        """
        Initialize SGD with momentum.
        
        Args:
            learning_rate: Learning rate
            momentum_rate: Momentum coefficient (typically 0.9)
        """
        self.learning_rate = learning_rate
        self.momentum_rate = momentum_rate
        self.velocity = None
    
    def calculate_update(self, weight_tensor, gradient_tensor):
        """
        Calculate weight update using SGD with momentum.
        
        Args:
            weight_tensor: Current weights
            gradient_tensor: Gradients
            
        Returns:
            Updated weights
        """
        # Initialize velocity on first call
        if self.velocity is None:
            self.velocity = np.zeros_like(weight_tensor)
        
        # Update velocity: v = momentum * v - learning_rate * gradient
        self.velocity = self.momentum_rate * self.velocity - self.learning_rate * gradient_tensor
        
        # Update weights
        return weight_tensor + self.velocity


class Adam:
    """
    Adam (Adaptive Moment Estimation) optimizer.
    """
    
    def __init__(self, learning_rate, mu, rho):
        """
        Initialize Adam optimizer.
        
        Args:
            learning_rate: Learning rate
            mu: Exponential decay rate for first moment (typically 0.9)
            rho: Exponential decay rate for second moment (typically 0.999)
        """
        self.learning_rate = learning_rate
        self.mu = mu
        self.rho = rho
        self.v = None  # First moment (mean)
        self.r = None  # Second moment (variance)
        self.t = 0     # Time step
        self.eps = 1e-8  # Small constant for numerical stability
    
    def calculate_update(self, weight_tensor, gradient_tensor):
        """
        Calculate weight update using Adam.
        
        Args:
            weight_tensor: Current weights
            gradient_tensor: Gradients
            
        Returns:
            Updated weights
        """
        # Initialize moments on first call
        if self.v is None:
            self.v = np.zeros_like(weight_tensor)
            self.r = np.zeros_like(weight_tensor)
        
        # Increment time step
        self.t += 1
        
        # Update biased first moment estimate
        self.v = self.mu * self.v + (1 - self.mu) * gradient_tensor
        
        # Update biased second moment estimate
        self.r = self.rho * self.r + (1 - self.rho) * (gradient_tensor ** 2)
        
        # Compute bias-corrected first moment estimate
        v_hat = self.v / (1 - self.mu ** self.t)
        
        # Compute bias-corrected second moment estimate
        r_hat = self.r / (1 - self.rho ** self.t)
        
        # Update weights
        update = weight_tensor - self.learning_rate * v_hat / (np.sqrt(r_hat) + self.eps)
        
        return update
