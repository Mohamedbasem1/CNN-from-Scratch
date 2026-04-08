"""
Base Layer class for all neural network layers.
"""


class BaseLayer:
    """
    Base class for all layers in the neural network.
    
    Attributes:
        trainable (bool): Indicates whether the layer has trainable parameters.
    """
    
    def __init__(self):
        self.trainable = False
