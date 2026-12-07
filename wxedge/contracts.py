"""Contratos de temperatura: intervalos, redondeo de resolución y probabilidades por intervalo.

Reglas modeladas (mercados de temperatura de Polymarket, versión de diciembre de 2026):
  * Valor que califica: máximo del grupo T (décimas de °C) de los METAR rutinarios del día local;
    si un METAR no trae grupo T, cuenta la temperatura entera del cuerpo.
  * Redondeo al entero más cercano con mitades hacia arriba (13.9 -> 14, 16.5 -> 17,
    -1.7 -> -2, -8.5 -> -8). En mercados en °F se convierte primero °C -> °F.
  * Si no hay datos suficientes, el mercado se resuelve al intervalo más bajo.

Toda la aritmética de redondeo se hace con enteros para evitar errores de coma flotante.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

import numpy as np

# --------------------------------------------------------------------------------------
# Redondeo y conversión exactos
# --------------------------------------------------------------------------------------


def tenths_c_to_whole_c(t: int | np.ndarray) -> int | np.ndarray:
    """Décimas de °C -> °C entero, mitades hacia arriba (floor(t/10 + 0.5))."""
    return (np.asarray(t) + 5) // 10 if isinstance(t, np.ndarray) else (t + 5) // 10


def tenths_c_to_whole_f(t: int | np.ndarray) -> int | np.ndarray:
    """Décimas de °C -> °F entero, mitades hacia arriba.

    F = 9t/50 + 32  =>  floor(F + 0.5) = floor((9t + 1625) / 50).
    """
    return (9 * np.asarray(t) + 1625) // 50 if isinstance(t, np.ndarray) else (9 * t + 1625) // 50


def qualifying_value(tenths_c: int | np.ndarray, unit: str) -> int | np.ndarray:
    unit = unit.upper()
    if unit == "F":
        return tenths_c_to_whole_f(tenths_c)
    if unit == "C":
        return tenths_c_to_whole_c(tenths_c)
    raise ValueError(f"unidad desconocida: {unit}")


def c_to_f(c):
    return np.asarray(c) * 9.0 / 5.0 + 32.0


def f_to_c(f):
    return (np.asarray(f) - 32.0) * 5.0 / 9.0


# --------------------------------------------------------------------------------------
# Intervalos (brackets)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bracket:
    """Intervalo inclusivo sobre el valor entero de resolución (None = abierto)."""

    label: str
    lo: int | None
    hi: int | None
    unit: str  # 'F' o 'C'

    def contains(self, v: int) -> bool:
        return (self.lo is None or v >= self.lo) and (self.hi is None or v <= self.hi)


_NUM = r"(-?\d+)"
_DEG = r"\s*(?:°|º)?\s*([FfCc])"
_PATTERNS = [
    (re.compile(rf"^\s*{_NUM}{_DEG}\s+or\s+(?:below|lower|less)\s*$", re.I), "le"),
    (re.compile(rf"^\s*{_NUM}{_DEG}\s+or\s+(?:higher|above|more)\s*$", re.I), "ge"),
    (re.compile(rf"^\s*{_NUM}\s*(?:-|–|to)\s*{_NUM}{_DEG}\s*$", re.I), "range"),
    (re.compile(rf"^\s*{_NUM}{_DEG}\s*$", re.I), "eq"),
]


def parse_bracket(label: str) -> Bracket:
    """Convierte etiquetas como '40-41°F', '39°F or below', '18°C or higher', '14°C'."""
    text = label.replace("−", "-").strip()
    for rx, kind in _PATTERNS:
        m = rx.match(text)
        if not m:
            continue
        if kind == "range":
            a, b, unit = int(m.group(1)), int(m.group(2)), m.group(3).upper()
            return Bracket(label, min(a, b), max(a, b), unit)
        n, unit = int(m.group(1)), m.group(2).upper()
        if kind == "le":
            return Bracket(label, None, n, unit)
        if kind == "ge":
            return Bracket(label, n, None, unit)
        return Bracket(label, n, n, unit)
    raise ValueError(f"etiqueta de intervalo no reconocida: {label!r}")


def parse_brackets(labels: Iterable[str]) -> list[Bracket]:
    out = sorted((parse_bracket(x) for x in labels), key=lambda b: (b.lo if b.lo is not None else -10**9))
    units = {b.unit for b in out}
    if len(units) != 1:
        raise ValueError(f"unidades mezcladas en un evento: {units}")
    return out


def validate_partition(brackets: Sequence[Bracket]) -> None:
    """Comprueba que los intervalos cubren todos los enteros sin huecos ni solapes."""
    if brackets[0].lo is not None or brackets[-1].hi is not None:
        raise ValueError("los intervalos extremos deben ser abiertos")
    for a, b in zip(brackets, brackets[1:]):
        if a.hi is None or b.lo is None or b.lo != a.hi + 1:
            raise ValueError(f"hueco o solape entre {a.label!r} y {b.label!r}")


def bracket_index(brackets: Sequence[Bracket], value: int) -> int:
    for i, b in enumerate(brackets):
        if b.contains(value):
            return i
    raise ValueError(f"valor {value} fuera de los intervalos")


def make_brackets(center: int, unit: str, n_inner: int | None = None) -> list[Bracket]:
    """Genera intervalos al estilo Polymarket: 2 °F o 1 °C por intervalo, con colas abiertas."""
    unit = unit.upper()
    width = 2 if unit == "F" else 1
    n_inner = n_inner or 9
    start = center - (n_inner // 2) * width
    if unit == "F" and start % 2:  # en EE. UU. los intervalos empiezan en número par (40-41, 42-43)
        start -= 1
    out = [Bracket(f"{start - 1}°{unit} or below", None, start - 1, unit)]
    for k in range(n_inner):
        lo = start + k * width
        hi = lo + width - 1
        label = f"{lo}-{hi}°{unit}" if width > 1 else f"{lo}°{unit}"
        out.append(Bracket(label, lo, hi, unit))
    last = start + n_inner * width
    out.append(Bracket(f"{last}°{unit} or higher", last, None, unit))
    validate_partition(out)
    return out


# --------------------------------------------------------------------------------------
# Distribuciones del valor continuo (°C) y su paso a intervalos
# --------------------------------------------------------------------------------------


class Dist(Protocol):
    def cdf(self, x: np.ndarray) -> np.ndarray: ...

    def ppf(self, q: float) -> float: ...


def bracket_probs(
    dist: Dist,
    brackets: Sequence[Bracket],
    scale: str = "tenths",
    outage_prob: float = 0.0,
) -> np.ndarray:
    """Probabilidad de cada intervalo dado un pronóstico continuo de la máxima en °C.

    scale='tenths': el valor reportado tiene resolución de 0,1 °C (grupo T del METAR).
    scale='whole' : el valor reportado es un entero en °C (METAR sin grupo T).
    outage_prob   : probabilidad de que falten datos; las reglas la asignan al intervalo más bajo.
    """
    unit = brackets[0].unit
    lo_c, hi_c = dist.ppf(1e-7), dist.ppf(1 - 1e-7)
    if scale == "tenths":
        t = np.arange(math.floor(lo_c * 10) - 2, math.ceil(hi_c * 10) + 3)
        edges = np.concatenate([[(t[0] - 0.5) / 10], (t + 0.5) / 10])
        values = qualifying_value(t, unit)
    elif scale == "whole":
        t = np.arange(math.floor(lo_c) - 2, math.ceil(hi_c) + 3)
        edges = np.concatenate([[t[0] - 0.5], t + 0.5])
        values = qualifying_value(t * 10, unit)
    else:
        raise ValueError(scale)
    cdf = dist.cdf(edges)
    pmf = np.diff(cdf)
    pmf[0] += cdf[0]  # masa por debajo de la rejilla
    pmf[-1] += 1.0 - cdf[-1]  # masa por encima
    probs = np.zeros(len(brackets))
    for i, b in enumerate(brackets):
        mask = np.ones_like(values, dtype=bool)
        if b.lo is not None:
            mask &= values >= b.lo
        if b.hi is not None:
            mask &= values <= b.hi
        probs[i] = pmf[mask].sum()
    probs = np.clip(probs, 0.0, None)
    probs /= probs.sum()
    if outage_prob > 0:
        probs = (1 - outage_prob) * probs
        probs[0] += outage_prob
    return probs


def bracket_edges_c(brackets: Sequence[Bracket]) -> list[tuple[float, float]]:
    """Bordes aproximados de cada intervalo en °C continuos (para gráficos)."""
    out = []
    for b in brackets:
        lo = -np.inf if b.lo is None else b.lo - 0.5
        hi = np.inf if b.hi is None else b.hi + 0.5
        if b.unit == "F":
            lo, hi = float(f_to_c(lo)), float(f_to_c(hi))
        out.append((lo, hi))
    return out


def normalize_market_probs(mids: Sequence[float]) -> np.ndarray:
    """Probabilidades implícitas normalizadas: los puntos medios de un evento no suman 1."""
    m = np.clip(np.asarray(mids, dtype=float), 1e-4, 1.0)
    return m / m.sum()
