"""Update-local minimization of scalar selection loss."""
from math import isfinite

class Incumbent:
    def __init__(self, initial, patience):
        if not isfinite(initial):
            raise ValueError("Nonfinite initial loss")
        if patience is not None and (type(patience) is not int or patience < 1):
            raise ValueError("Expected positive integer patience")
        self.best = initial
        self.patience = patience
        self.last = self.generation = 0
        self.history = [(0, initial)]

    def step(self, loss):
        if not isfinite(loss) or loss > self.best:
            raise RuntimeError("Invalid loss or lost elite")
        self.generation += 1
        if loss < self.best:
            self.best, self.last = loss, self.generation
            self.history.append((self.last, loss))
        return self.patience is not None and self.generation-self.last >= self.patience
