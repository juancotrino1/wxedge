"""Modelo preliminar v0-ens-bc: conjuntos multimodelo + corrección de sesgo por estación.

1. Para cada modelo de conjunto (ECMWF IFS ENS, GEFS, ICON EPS) se toma la máxima (o mínima)
   horaria de cada miembro dentro del día local de la estación.
2. Se corrige el sesgo de la estación con la diferencia media entre lo observado (METAR) y el
   pronóstico determinista del día anterior de los últimos ~45 días (Open-Meteo Previous Runs).
3. La distribución es una mezcla de normales (una por modelo). Si la dispersión del conjunto es
   menor que el error típico medido en la calibración, se agrega la diferencia (los conjuntos
   suelen ser demasiado seguros para una estación concreta).
4. Durante el día se combina con lo ya observado: valor final = max(observado, resto del día).
5. Las mínimas se tratan como máximas de la temperatura con el signo cambiado.

Es un modelo NO validado. Sus probabilidades se comparan con el mercado y se puntúan a diario.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from ..contracts import Bracket, bracket_probs, c_to_f
from ..dists import MixtureDist, NormalDist, TruncatedMaxDist
from .config import PARAMS


@dataclass
class NegDist:
    """Distribución de T = -X a partir de la de X (para trabajar las mínimas como máximas)."""

    d: object

    def cdf(self, t):
        return 1.0 - self.d.cdf(-np.asarray(t, dtype=float))

    def ppf(self, q: float) -> float:
        return -self.d.ppf(1.0 - q)

    def mean(self) -> float:
        return -self.d.mean()

    def sd(self) -> float:
        return self.d.sd()


@dataclass
class _Punto:
    """Distribución degenerada (no quedan horas por observar)."""

    x: float

    def cdf(self, v):
        return np.where(np.asarray(v, dtype=float) >= self.x, 1.0, 0.0)

    def ppf(self, q):
        return self.x

    def mean(self):
        return self.x

    def sd(self):
        return 0.0


def rmse_shrink(rmse: float | None, n: int, prior: float, peso: float) -> float:
    if rmse is None or not np.isfinite(rmse) or n <= 0:
        return prior
    return float(math.sqrt((n * rmse**2 + peso * prior**2) / (n + peso)))


def parametros_calibracion(cal: dict | None, tipo: str, plazo: int) -> tuple[float, float, int]:
    """(sesgo °C, error típico °C, n) para el tipo y el plazo en días (0 = mismo día)."""
    p = PARAMS
    if not cal or tipo not in cal:
        bias, n, r1, r2 = 0.0, 0, None, None
    else:
        c = cal[tipo]
        n = int(c.get("n") or 0)
        n_eff = float(c.get("n_eff") or n)
        bias = float(c.get("sesgo") or 0.0) * n_eff / (n_eff + 5.0)  # sesgos con pocos días se encogen
        r1, r2 = c.get("rmse1"), c.get("rmse2")
    rm1 = rmse_shrink(r1, n, p.rmse_prior_c, p.rmse_prior_peso)
    rm2 = rmse_shrink(r2, n, p.rmse_prior_c * 1.2, p.rmse_prior_peso)
    if plazo <= 0:
        rm = max(0.85 * rm1, 0.5)
    elif plazo == 1:
        rm = max(rm1, 0.6)
    else:
        rm = max(rm2, 0.7) * (1.15 ** max(0, plazo - 2))
    return bias, rm, n


def _mezcla(extremos: dict[str, np.ndarray], sesgo_x: float, rmse: float) -> MixtureDist | None:
    comps, mus, sds = [], [], []
    for mod, v in extremos.items():
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if v.size < 3:
            continue
        mus.append(float(v.mean()) + sesgo_x)
        sds.append(float(v.std(ddof=1)) if v.size > 1 else 0.0)
    if not mus:
        return None
    w_var = float(np.mean(np.square(sds)) + (np.var(mus) if len(mus) > 1 else 0.0))
    tau2 = max(rmse**2 - w_var, PARAMS.tau_min_c**2)
    for mu, sd in zip(mus, sds):
        comps.append(NormalDist(mu, math.sqrt(sd**2 + tau2)))
    return MixtureDist(comps)


@dataclass
class Prediccion:
    probs: np.ndarray
    media_c: float
    sd_c: float
    p10: float
    p50: float
    p90: float          # cuantiles en la unidad del mercado
    plazo: int
    observado: float | None   # extremo observado hasta ahora, en la unidad del mercado
    observado_decimas: int | None
    modelos: list[str]
    n_miembros: int
    sesgo_c: float
    rmse_c: float
    escala: str


def predecir(tipo: str, brackets: list[Bracket], tz: str, dia: date, ahora: datetime,
             extremos_dia: dict[str, np.ndarray], extremos_resto: dict[str, np.ndarray] | None,
             observado_decimas: int | None, cal: dict | None, escala: str,
             error_actual_c: float | None = None) -> Prediccion | None:
    """Distribución del valor de resolución y probabilidad de cada intervalo.

    error_actual_c: última temperatura observada menos la media del conjunto a esa hora; durante
    el día desplaza la mitad de ese error sobre las horas que faltan (el error persiste unas horas).
    """
    zona = ZoneInfo(tz)
    hoy_local = ahora.astimezone(zona).date()
    plazo = (dia - hoy_local).days
    sesgo, rmse, _ = parametros_calibracion(cal, tipo, plazo)
    signo = 1.0 if tipo == "max" else -1.0
    # espacio X: X = T para máximas, X = -T para mínimas
    ext_x = {m: signo * np.asarray(v, dtype=float) for m, v in extremos_dia.items()}
    sesgo_x = signo * sesgo
    dist_x = _mezcla(ext_x, sesgo_x, rmse)
    obs_c = None if observado_decimas is None else observado_decimas / 10.0
    if plazo == 0 and obs_c is not None:
        resto = {m: signo * np.asarray(v, dtype=float) for m, v in (extremos_resto or {}).items()}
        ajuste = 0.0
        if error_actual_c is not None and np.isfinite(error_actual_c):
            # el sesgo de la estación ya está en el error actual: se usa en su lugar, no además
            ajuste = signo * 0.5 * float(np.clip(error_actual_c, -6, 6)) - 0.5 * sesgo_x
        dist_resto = _mezcla(resto, sesgo_x + ajuste, 0.8 * rmse) if resto else None
        dist_x = TruncatedMaxDist(dist_resto or _Punto(signo * obs_c - 50.0), signo * obs_c)
    if dist_x is None:
        return None
    dist_t = dist_x if tipo == "max" else NegDist(dist_x)
    probs = bracket_probs(dist_t, brackets, scale=escala)
    unidad = brackets[0].unit

    def u(c):
        return float(c_to_f(c)) if unidad == "F" else float(c)

    q10, q50, q90 = (u(dist_t.ppf(q)) for q in (0.1, 0.5, 0.9))
    mean_c = float(dist_t.mean())
    sd_c = float(dist_t.sd())
    obs_u = None
    if observado_decimas is not None and plazo == 0:
        from ..contracts import qualifying_value
        obs_u = int(qualifying_value(int(observado_decimas), unidad))
    return Prediccion(
        probs=probs, media_c=mean_c, sd_c=sd_c, p10=q10, p50=q50, p90=q90, plazo=plazo,
        observado=obs_u, observado_decimas=observado_decimas if plazo == 0 else None,
        modelos=sorted(extremos_dia), n_miembros=int(sum(len(v) for v in extremos_dia.values())),
        sesgo_c=sesgo, rmse_c=rmse, escala=escala,
    )


# ------------------------------------------------------------------------------ calibración


def calibrar(prev: dict, obs_diarios: dict[date, dict], tz: str) -> dict:
    """Sesgo y error típico (°C) de la media multimodelo a 1 y 2 días frente al METAR.

    prev: salida de weather.previous_runs; obs_diarios: {día: {'max': °C, 'min': °C}} completos.
    """
    zona = ZoneInfo(tz)
    t = np.asarray(prev.get("t", []), dtype=np.int64)
    ultimo = max(obs_diarios) if obs_diarios else None
    out = {}
    for tipo in ("max", "min"):
        res = {"d1": [], "d2": []}
        edades = {"d1": [], "d2": []}
        for dia, o in obs_diarios.items():
            if o.get(tipo) is None:
                continue
            a = int(datetime(dia.year, dia.month, dia.day, tzinfo=zona).timestamp())
            b = a + 86400
            sel = (t >= a) & (t < b)
            if sel.sum() < 20:
                continue
            for k in ("d1", "d2"):
                vals = []
                for serie in prev.get(k, {}).values():
                    x = np.asarray(serie, dtype=float)
                    if x.size != t.size:
                        continue
                    x = x[sel]
                    if np.isfinite(x).sum() < 20:
                        continue
                    vals.append(np.nanmax(x) if tipo == "max" else np.nanmin(x))
                if vals:
                    res[k].append(o[tipo] - float(np.mean(vals)))
                    edades[k].append((ultimo - dia).days)
        e1, e2 = np.asarray(res["d1"]), np.asarray(res["d2"])
        if e1.size == 0:
            continue
        # los días recientes pesan más (vida media de 14 días): el sesgo cambia con la estación
        w1 = 0.5 ** (np.asarray(edades["d1"]) / 14.0)
        sesgo = float(np.sum(w1 * e1) / np.sum(w1))
        n_eff = float(np.sum(w1) ** 2 / np.sum(w1**2))
        rm1 = float(np.sqrt(np.sum(w1 * (e1 - sesgo) ** 2) / np.sum(w1)))
        rm2 = None
        if e2.size:
            w2 = 0.5 ** (np.asarray(edades["d2"]) / 14.0)
            rm2 = float(np.sqrt(np.sum(w2 * (e2 - sesgo) ** 2) / np.sum(w2)))
        out[tipo] = {
            "n": int(e1.size), "n_eff": round(n_eff, 1),
            "sesgo": round(sesgo, 3), "sesgo_plano": round(float(e1.mean()), 3),
            "rmse1": round(rm1, 3), "rmse2": None if rm2 is None else round(rm2, 3),
            "mae1_crudo": round(float(np.mean(np.abs(e1))), 3),
        }
    return out


def mediana_intervalos(brackets: list[Bracket], probs) -> float | None:
    """Mediana aproximada (en la unidad del mercado) de una distribución sobre intervalos."""
    p = np.asarray([0.0 if x is None else float(x) for x in probs], dtype=float)
    if p.sum() <= 0:
        return None
    p = p / p.sum()
    c = np.cumsum(p)
    i = int(min(np.searchsorted(c, 0.5), len(p) - 1))
    b = brackets[i]
    ancho = 2 if b.unit == "F" else 1
    lo = b.lo if b.lo is not None else b.hi - ancho + 1
    hi = b.hi if b.hi is not None else b.lo + ancho - 1
    prev = c[i - 1] if i > 0 else 0.0
    frac = (0.5 - prev) / max(p[i], 1e-9)
    return float(lo - 0.5 + frac * (hi - lo + 1))
