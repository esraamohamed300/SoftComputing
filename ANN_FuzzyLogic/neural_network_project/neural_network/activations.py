"""Activation functions. Each derivative is written in terms of the neuron's OUTPUT."""
import math


class Sigmoid:
    name = "sigmoid"

    def __call__(self, x):
        # Two forms of the same formula, to avoid overflow for large |x|
        if x >= 0:
            return 1 / (1 + math.exp(-x))
        return math.exp(x) / (1 + math.exp(x))

    def derivative(self, output):
        return output * (1 - output)


class Tanh:
    name = "tanh"

    def __call__(self, x):
        return math.tanh(x)

    def derivative(self, output):
        return 1 - output ** 2


class ReLU:
    name = "relu"

    def __call__(self, x):
        return max(0.0, x)

    def derivative(self, output):
        return 1.0 if output > 0 else 0.0


class Linear:
    name = "linear"

    def __call__(self, x):
        return x

    def derivative(self, output):
        return 1.0


ACTIVATIONS = {cls.name: cls for cls in (Sigmoid, Tanh, ReLU, Linear)}


def get_activation(name):
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation '{name}'. Choose from {list(ACTIVATIONS)}")
    return ACTIVATIONS[name]()
