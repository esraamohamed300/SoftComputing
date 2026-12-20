"""The neural network: architecture, training, evaluation, prediction, save/load."""
import json
import random
from dataclasses import dataclass

from .layer import Layer


@dataclass
class Hyperparameters:
    learning_rate: float = 0.3
    epochs: int = 10000
    batch_size: int = 1          # 1 = stochastic gradient descent
    shuffle: bool = False
    seed: int = 42
    print_every: int = 1000      # 0 = silent


class NeuralNetwork:

    def __init__(self, layer_sizes, activations=None, use_bias=None, seed=42):
        if len(layer_sizes) < 2 or any(n < 1 for n in layer_sizes):
            raise ValueError("Need at least an input and an output layer, each of size >= 1")
        count = len(layer_sizes) - 1
        activations = activations or ["sigmoid"] * count
        use_bias = [True] * count if use_bias is None else use_bias
        if len(activations) != count or len(use_bias) != count:
            raise ValueError(f"activations and use_bias must each have {count} items")

        self.layer_sizes = list(layer_sizes)
        rng = random.Random(seed)
        self.layers = [
            Layer(layer_sizes[i], layer_sizes[i + 1], activations[i], use_bias[i], rng)
            for i in range(count)
        ]

    def set_weights(self, weights):
        if len(weights) != len(self.layers):
            raise ValueError(f"Expected weights for {len(self.layers)} layers")
        for layer, w in zip(self.layers, weights):
            layer.set_weights(w)

    def forward(self, x):
        if len(x) != self.layer_sizes[0]:
            raise ValueError(f"Expected {self.layer_sizes[0]} inputs, got {len(x)}")
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, predicted, target):
        errors = [p - t for p, t in zip(predicted, target)]
        for layer in reversed(self.layers):
            errors = layer.backward(errors)

    @staticmethod
    def loss(predicted, target):
        return sum((p - t) ** 2 for p, t in zip(predicted, target)) / 2

    def train(self, X, Y, params=None):
        params = params or Hyperparameters()
        self._check_data(X, Y)
        if params.batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        rng = random.Random(params.seed)
        order = list(range(len(X)))
        history = []

        for epoch in range(1, params.epochs + 1):
            if params.shuffle:
                rng.shuffle(order)
            total = 0.0

            for start in range(0, len(order), params.batch_size):
                batch = order[start:start + params.batch_size]
                for i in batch:
                    predicted = self.forward(X[i])
                    total += self.loss(predicted, Y[i])
                    self.backward(predicted, Y[i])
                for layer in self.layers:
                    layer.update(params.learning_rate, len(batch))

            history.append(total / len(X))
            if params.print_every and epoch % params.print_every == 0:
                print(f"Epoch {epoch:>6}  Loss {history[-1]:.6f}")

        return history

    def predict(self, X):
        return [self.forward(x) for x in X]

    def evaluate(self, X, Y, task="classification"):
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self._check_data(X, Y)
        predictions = self.predict(X)
        pairs = [(p, t) for row, target in zip(predictions, Y)
                 for p, t in zip(row, target)]
        results = {
            "loss": sum(self.loss(p, t) for p, t in zip(predictions, Y)) / len(Y),
            "mse": sum((p - t) ** 2 for p, t in pairs) / len(pairs),
            "mae": sum(abs(p - t) for p, t in pairs) / len(pairs),
        }
        if task == "classification":
            correct = sum(self._label(p) == self._label(t)
                          for p, t in zip(predictions, Y))
            results["accuracy"] = correct / len(Y)
        return results

    def save(self, path):
        data = {
            "layer_sizes": self.layer_sizes,
            "activations": [layer.activation.name for layer in self.layers],
            "use_bias": [layer.use_bias for layer in self.layers],
            "weights": [layer.weights for layer in self.layers],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        model = cls(data["layer_sizes"], data["activations"], data["use_bias"])
        model.set_weights(data["weights"])
        return model

    @staticmethod
    def _label(values):
        # One output: threshold at 0.5 (targets 0/1). Several: largest wins (one-hot).
        if len(values) == 1:
            return int(values[0] >= 0.5)
        return values.index(max(values))

    def _check_data(self, X, Y):
        if not X or len(X) != len(Y):
            raise ValueError("X and Y must be non-empty and the same length")
        if any(len(y) != self.layer_sizes[-1] for y in Y):
            raise ValueError(f"Each target needs {self.layer_sizes[-1]} values")
