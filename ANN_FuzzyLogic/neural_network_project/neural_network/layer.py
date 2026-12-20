"""A fully connected layer: its weights, forward pass and backward pass."""
import random

from .activations import get_activation


class Layer:

    def __init__(self, n_inputs, n_neurons, activation="sigmoid",
                 use_bias=True, rng=None):
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.activation = get_activation(activation)
        self.use_bias = use_bias

        rng = rng or random.Random()
        size = n_inputs + int(use_bias)  # the bias weight is stored first
        self.weights = [[rng.uniform(-1, 1) for _ in range(size)]
                        for _ in range(n_neurons)]
        self._reset_gradients()

    def set_weights(self, weights):
        size = self.n_inputs + int(self.use_bias)
        if len(weights) != self.n_neurons or any(len(w) != size for w in weights):
            raise ValueError(f"Expected {self.n_neurons} neurons with {size} weights each")
        self.weights = [list(neuron) for neuron in weights]

    def forward(self, inputs):
        self.inputs = ([1] if self.use_bias else []) + list(inputs)
        self.outputs = [
            self.activation(sum(w * x for w, x in zip(neuron, self.inputs)))
            for neuron in self.weights
        ]
        return self.outputs

    def backward(self, output_errors):
        """Takes dLoss/dOutput, stores the gradients, returns dLoss/dInput."""
        deltas = [e * self.activation.derivative(o)
                  for e, o in zip(output_errors, self.outputs)]

        for j, delta in enumerate(deltas):
            for i, x in enumerate(self.inputs):
                self.gradients[j][i] += delta * x

        offset = int(self.use_bias)
        return [sum(d * neuron[i + offset] for d, neuron in zip(deltas, self.weights))
                for i in range(self.n_inputs)]

    def update(self, learning_rate, batch_count):
        for neuron, grads in zip(self.weights, self.gradients):
            for i in range(len(neuron)):
                neuron[i] -= learning_rate * grads[i] / batch_count
        self._reset_gradients()

    def _reset_gradients(self):
        self.gradients = [[0.0] * len(neuron) for neuron in self.weights]
