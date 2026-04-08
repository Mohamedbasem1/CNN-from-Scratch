"""
Loss functions for neural network training.
"""
import numpy as np


class CrossEntropyLoss:
    """
    Cross-entropy loss for multi-class classification.
    
    Loss = -sum(y_true * log(y_pred))
    """
    
    def __init__(self):
        """Initialize cross-entropy loss."""
        self._prediction_tensor = None
    
    def forward(self, prediction_tensor, label_tensor):
        """
        Compute cross-entropy loss.
        
        Args:
            prediction_tensor: Predicted probabilities (batch_size, num_classes)
            label_tensor: One-hot encoded labels (batch_size, num_classes)
            
        Returns:
            Scalar loss value
        """
        self._prediction_tensor = prediction_tensor
        
        # Add small epsilon to avoid log(0)
        eps = np.finfo(float).eps
        
        # Compute cross-entropy loss
        # Loss = -sum(y_true * log(y_pred))
        loss = -np.sum(label_tensor * np.log(prediction_tensor + eps))
        
        return loss
    
    def backward(self, label_tensor):
        """
        Compute gradient of cross-entropy loss.
        
        Args:
            label_tensor: One-hot encoded labels
            
        Returns:
            Gradient w.r.t. predictions
        """
        # Gradient of cross-entropy: -y_true / y_pred
        eps = np.finfo(float).eps
        return -label_tensor / (self._prediction_tensor + eps)
