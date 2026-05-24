import numpy as np
import time

class OneEuroFilter:
    def __init__(self, t0, x0, dx0=0.0, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = x0
        self.dx_prev = float(dx0)
        self.t_prev = float(t0)

    def __call__(self, t, x):
        t = float(t)
        te = t - self.t_prev
        if te <= 0:
            return self.x_prev
            
        # Update the derivative filter
        a_d = self._alpha(te, self.d_cutoff)
        dx = (x - self.x_prev) / te
        dx_hat = self._exponential_smoothing(a_d, dx, self.dx_prev)

        # The cutoff frequency depends on the derivative
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(te, cutoff)
        x_hat = self._exponential_smoothing(a, x, self.x_prev)

        # Update prev values
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t

        return x_hat

    def _alpha(self, te, cutoff):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def _exponential_smoothing(self, a, x, x_prev):
        return a * x + (1 - a) * x_prev

class LandmarkSmoother:
    def __init__(self):
        self.filters = {} # id -> filter

    def smooth(self, hand_id, lm_id, x, y, z):
        key = f"{hand_id}_{lm_id}"
        t = time.time()
        
        if key not in self.filters:
            self.filters[key] = (
                OneEuroFilter(t, x, min_cutoff=0.1, beta=0.01),
                OneEuroFilter(t, y, min_cutoff=0.1, beta=0.01),
                OneEuroFilter(t, z, min_cutoff=0.1, beta=0.01)
            )
            return x, y, z
            
        fx, fy, fz = self.filters[key]
        return fx(t, x), fy(t, y), fz(t, z)
