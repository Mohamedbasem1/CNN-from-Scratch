"""
Neural Network class for building and training neural networks.
"""
import numpy as np


class NeuralNetwork:
    """
    Neural network that chains multiple layers together.
    """
    
    def __init__(self, optimizer, weights_initializer, bias_initializer):
        """
        Initialize neural network.
        
        Args:
            optimizer: Optimizer for training
            weights_initializer: Initializer for weights
            bias_initializer: Initializer for bias
        """
        self.optimizer = optimizer
        self.weights_initializer = weights_initializer
        self.bias_initializer = bias_initializer
        self.loss = []
        self.layers = []
        self.data_layer = None
        self.loss_layer = None
    
    def forward(self):
        """
        Forward pass through the network.
        
        Returns:
            Output of the last layer and loss
        """
        # Get input and labels from data layer
        input_tensor, self.label_tensor = self.data_layer.next()
        
        # Forward through all layers
        activation = input_tensor
        for layer in self.layers:
            activation = layer.forward(activation)
        
        # Compute loss
        loss = self.loss_layer.forward(activation, self.label_tensor)
        
        return loss
    
    def backward(self):
        """
        Backward pass through the network.
        """
        # Backward through loss layer
        error_tensor = self.loss_layer.backward(self.label_tensor)
        
        # Backward through all layers in reverse
        for layer in reversed(self.layers):
            error_tensor = layer.backward(error_tensor)
    
    def append_layer(self, layer):
        """
        Add a layer to the network.
        
        Args:
            layer: Layer to add
        """
        # If layer is trainable, set optimizer and initialize
        if layer.trainable:
            # Set optimizer (create a copy for each layer)
            import copy
            layer.optimizer = copy.deepcopy(self.optimizer)
            
            # Initialize weights
            layer.initialize(self.weights_initializer, self.bias_initializer)
        
        self.layers.append(layer)
    
    def train(self, iterations):
        """
        Train the network for a given number of iterations.
        
        Args:
            iterations: Number of training iterations
        """
        for i in range(iterations):
            loss = self.forward()
            self.loss.append(loss)
            self.backward()
    
    def test(self, input_tensor):
        """
        Test the network on given input.
        
        Args:
            input_tensor: Input data
            
        Returns:
            Network output
        """
        activation = input_tensor
        for layer in self.layers:
            activation = layer.forward(activation)
        return activation
