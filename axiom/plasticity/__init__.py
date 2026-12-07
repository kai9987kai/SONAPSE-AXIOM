"""Reward-gated local calibration with separate eligibility and consolidation."""
import numpy as np


class Calibrator:
    def __init__(self, rate=0.12):
        self.rate = rate
        self.fast = np.zeros((4, 16))
        self.slow = np.zeros_like(self.fast)
        self.eligibility = np.zeros_like(self.fast)
        self.observations = 0

    def update(self, sensor, expected, prediction, reward=1.0):
        x = np.clip(np.asarray(sensor, dtype=np.float64), -3, 3)
        x /= max(1.0, np.linalg.norm(x))
        target = np.eye(4)[expected]
        error = target - np.eye(4)[prediction]
        self.eligibility *= 0.35
        self.eligibility += error[:, None] * x[None, :]
        self.fast *= 0.98
        self.fast += self.rate * np.clip(reward, 0, 1) * self.eligibility
        np.clip(self.fast, -0.45, 0.45, out=self.fast)
        self.observations += 1
        if self.observations % 8 == 0:
            self.slow *= 0.90
            self.slow += 0.10 * self.fast

    def score(self, sensor):
        return (self.fast + self.slow) @ np.clip(sensor, -3, 3)

    def decay(self):
        self.fast *= 0.50
        self.eligibility.fill(0)


def oja_update(weights, sensory, rate=0.03):
    x = np.asarray(sensory, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    y = float(w @ x)
    updated = w + rate * y * (x - y * w)
    return updated / max(1.0, np.linalg.norm(updated))
