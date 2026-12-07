"""Distribuciones predictivas para la temperatura máxima (en °C continuos)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats


@dataclass
class NormalDist:
    mu: float
    sigma: float

    def cdf(self, x):
        return stats.norm.cdf(x, self.mu, self.sigma)

    def pdf(self, x):
        return stats.norm.pdf(x, self.mu, self.sigma)

    def ppf(self, q: float) -> float:
        return float(stats.norm.ppf(q, self.mu, self.sigma))

    def mean(self) -> float:
        return self.mu

    def sd(self) -> float:
        return self.sigma


@dataclass
class MixtureDist:
    """Mezcla lineal (linear pool) de distribuciones."""

    components: list
    weights: np.ndarray = field(default_factory=lambda: np.array([]))

    def __post_init__(self):
        w = np.asarray(self.weights, dtype=float)
        if w.size == 0:
            w = np.ones(len(self.components))
        self.weights = w / w.sum()

    def cdf(self, x):
        return sum(w * c.cdf(x) for w, c in zip(self.weights, self.components))

    def pdf(self, x):
        return sum(w * c.pdf(x) for w, c in zip(self.weights, self.components))

    def ppf(self, q: float) -> float:
        lo = min(c.ppf(1e-9) for c in self.components) - 1.0
        hi = max(c.ppf(1 - 1e-9) for c in self.components) + 1.0
        return float(optimize.brentq(lambda x: self.cdf(x) - q, lo, hi))

    def mean(self) -> float:
        return float(sum(w * c.mean() for w, c in zip(self.weights, self.components)))

    def sd(self) -> float:
        m = self.mean()
        second = sum(w * (c.sd() ** 2 + c.mean() ** 2) for w, c in zip(self.weights, self.components))
        return float(np.sqrt(max(second - m**2, 1e-12)))


@dataclass
class TruncatedMaxDist:
    """Máxima final = max(máxima ya observada, máxima de las horas restantes).

    Útil en mercados del mismo día: la CDF es 0 por debajo de lo observado y
    tiene una masa puntual en el valor observado igual a P(R <= observado).
    """

    remaining: object  # distribución de la máxima de las horas que faltan
    observed_max_c: float

    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        return np.where(x < self.observed_max_c, 0.0, self.remaining.cdf(x))

    def ppf(self, q: float) -> float:
        p0 = float(self.remaining.cdf(self.observed_max_c))
        if q <= p0:
            return self.observed_max_c
        return self.remaining.ppf(q)

    def _grid(self):
        hi = max(self.observed_max_c, float(self.remaining.ppf(1 - 1e-6)))
        return np.linspace(self.observed_max_c, hi, 400) if hi > self.observed_max_c else None

    def mean(self) -> float:
        xs = self._grid()
        if xs is None:
            return float(self.observed_max_c)
        return float(self.observed_max_c + np.trapezoid(1 - self.cdf(xs), xs))

    def sd(self) -> float:
        xs = self._grid()
        if xs is None:
            return 0.0
        m = self.mean()
        ex2 = self.observed_max_c**2 + np.trapezoid(2 * xs * (1 - self.cdf(xs)), xs)
        return float(np.sqrt(max(ex2 - m**2, 1e-12)))
