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


def recortar(e: np.ndarray, k: float = 3.5) -> np.ndarray:
    """Recorta errores extremos (datos dudosos o días raros) a ±k desviaciones robustas alrededor de la mediana."""
    e = np.asarray(e, dtype=float)
    if e.size < 8:
        return e
    med = float(np.median(e))
    mad = float(np.median(np.abs(e - med))) * 1.4826
    s = max(mad, 0.3)
    return np.clip(e, med - k * s, med + k * s)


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
        e1, e2 = recortar(np.asarray(res["d1"])), recortar(np.asarray(res["d2"]))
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


# ------------------------------------------------------------------------------ v1: mezcla calibrada


def calibrar_v1(prev: dict, obs_diarios: dict[date, dict], tz: str, nbs_filas: list[dict] | None = None,
                potencia: float | None = None) -> dict:
    """Sesgo y error típico de cada modelo determinista (y del NBS) en la estación, y error de la mezcla.

    prev: weather.previous_runs con los modelos de PARAMS.det_modelos; obs_diarios: {día: {'max','min'} en °C}.
    Los días recientes pesan más (vida media de 14 días).
    """
    from .weather import nbs_para

    potencia = PARAMS.peso_potencia if potencia is None else potencia
    zona = ZoneInfo(tz)
    t = np.asarray(prev.get("t", []), dtype=np.int64)
    dias = sorted(obs_diarios)
    if not dias:
        return {}
    ultimo = dias[-1]
    out = {}
    for tipo in ("max", "min"):
        F = {"d1": {}, "d2": {}}
        O = {}
        for dia in dias:
            o = obs_diarios[dia].get(tipo)
            if o is None:
                continue
            O[dia] = o
            a = int(datetime(dia.year, dia.month, dia.day, tzinfo=zona).timestamp())
            sel = (t >= a) & (t < a + 86400)
            if sel.sum() >= 20:
                for k in ("d1", "d2"):
                    for m, serie in prev.get(k, {}).items():
                        x = np.asarray(serie, dtype=float)
                        if x.size != t.size:
                            continue
                        xs = x[sel]
                        if np.isfinite(xs).sum() >= 20:
                            F[k].setdefault(m, {})[dia] = float(np.nanmax(xs) if tipo == "max" else np.nanmin(xs))
            if nbs_filas:
                inicio = datetime(dia.year, dia.month, dia.day, tzinfo=zona).astimezone(timezone.utc)
                for k, antes in (("d1", inicio), ("d2", inicio - timedelta(days=1))):
                    v = nbs_para(nbs_filas, dia, tipo, emitido_antes=antes)
                    if v is not None:
                        F[k].setdefault("NBS", {})[dia] = v[0]
        if not O:
            continue
        modelos = {}
        for m, serie in F["d1"].items():
            ds = [d for d in serie if d in O]
            if len(ds) < 5:
                continue
            e = recortar(np.asarray([O[d] - serie[d] for d in ds]))
            w = 0.5 ** (np.asarray([(ultimo - d).days for d in ds]) / 14.0)
            b = float(np.sum(w * e) / np.sum(w))
            r1 = float(np.sqrt(np.sum(w * (e - b) ** 2) / np.sum(w)))
            r2 = None
            s2 = F["d2"].get(m, {})
            ds2 = [d for d in s2 if d in O]
            if len(ds2) >= 5:
                e2 = recortar(np.asarray([O[d] - s2[d] for d in ds2]))
                w2 = 0.5 ** (np.asarray([(ultimo - d).days for d in ds2]) / 14.0)
                r2 = float(np.sqrt(np.sum(w2 * (e2 - b) ** 2) / np.sum(w2)))
            modelos[m] = {"sesgo": round(b, 3), "rmse1": round(r1, 3), "rmse2": None if r2 is None else round(r2, 3), "n": len(ds)}
        if len(modelos) < 2:
            continue

        def mezcla(k: str, dia: date) -> float | None:
            xs, ws = [], []
            for m, st in modelos.items():
                v = F[k].get(m, {}).get(dia)
                if v is None or st["n"] < PARAMS.min_dias_modelo:
                    continue
                r = st["rmse1"] if k == "d1" or st["rmse2"] is None else st["rmse2"]
                xs.append(v + st["sesgo"])
                ws.append(1.0 / max(r, 0.3) ** potencia)
            return float(np.dot(xs, ws) / np.sum(ws)) if xs else None

        bl = {}
        for k in ("d1", "d2"):
            res, edad = [], []
            for d in O:
                v = mezcla(k, d)
                if v is not None:
                    res.append(O[d] - v)
                    edad.append((ultimo - d).days)
            if len(res) >= 8:
                w = 0.5 ** (np.asarray(edad) / 14.0)
                res = recortar(np.asarray(res))
                bl[f"rmse{k[1]}"] = round(float(np.sqrt(np.sum(w * np.square(res)) / np.sum(w))), 3)
                bl[f"n{k[1]}"] = len(res)
        if "rmse1" in bl:
            out[tipo] = {"modelos": modelos, "blend": bl}
    return out


def pesos_v1(cal_tipo: dict, disponibles, plazo: int, potencia: float | None = None) -> dict[str, tuple[float, float]]:
    potencia = PARAMS.peso_potencia if potencia is None else potencia
    out = {}
    for m in disponibles:
        st = (cal_tipo.get("modelos") or {}).get(m)
        if not st or (st.get("n") or 0) < PARAMS.min_dias_modelo:
            continue
        r = st["rmse1"] if plazo <= 1 or st.get("rmse2") is None else st["rmse2"]
        out[m] = (float(st["sesgo"]), 1.0 / max(float(r), 0.3) ** potencia)
    return out


def predecir_v1(tipo: str, brackets: list[Bracket], tz: str, dia: date, ahora: datetime, ext_det: dict[str, float],
                cal: dict | None, escala: str, ens_sd: float | None = None, observado_decimas: int | None = None,
                ext_resto: dict[str, float] | None = None, val_actual: dict[str, float] | None = None,
                t_obs_c: float | None = None) -> Prediccion | None:
    """Mezcla ponderada por el error de cada modelo en la estación; None si faltan datos (se usa v0)."""
    c = ((cal or {}).get("v1") or {}).get(tipo)
    if not c or not (c.get("blend") or {}).get("rmse1"):
        return None
    zona = ZoneInfo(tz)
    plazo = (dia - ahora.astimezone(zona).date()).days
    W = pesos_v1(c, [m for m, v in ext_det.items() if v is not None and np.isfinite(v)], plazo)
    if len(W) < 2:
        return None
    sw = sum(w for _, w in W.values())
    mu = sum(w * (ext_det[m] + b) for m, (b, w) in W.items()) / sw
    bl = c["blend"]
    base = bl["rmse1"] if plazo <= 1 else (bl.get("rmse2") or bl["rmse1"] * 1.2)
    if plazo <= 0:
        base *= 0.85
    elif plazo >= 3:
        base *= 1.15 ** (plazo - 2)
    sd = max(base * PARAMS.inflacion_oos, ens_sd or 0.0, PARAMS.sd_min_c)
    signo = 1.0 if tipo == "max" else -1.0
    dist_x = NormalDist(signo * mu, sd)
    obs_c = None if observado_decimas is None else observado_decimas / 10.0
    if plazo == 0 and obs_c is not None:
        Wr = {m: W[m] for m in W if ext_resto and ext_resto.get(m) is not None}
        if Wr:
            swr = sum(w for _, w in Wr.values())
            bruto = sum(w * ext_resto[m] for m, (b, w) in Wr.items()) / swr
            ajuste = sum(w * b for m, (b, w) in Wr.items()) / swr
            Wa = {m: W[m] for m in W if val_actual and val_actual.get(m) is not None}
            if Wa and t_obs_c is not None:
                swa = sum(w for _, w in Wa.values())
                err = t_obs_c - sum(w * val_actual[m] for m, (b, w) in Wa.items()) / swa
                ajuste = 0.5 * ajuste + 0.5 * float(np.clip(err, -6, 6))
            resto = NormalDist(signo * (bruto + ajuste), max(0.8 * sd, 0.35))
        else:
            resto = _Punto(signo * obs_c - 50.0)
        dist_x = TruncatedMaxDist(resto, signo * obs_c)
    dist_t = dist_x if tipo == "max" else NegDist(dist_x)
    probs = bracket_probs(dist_t, brackets, scale=escala)
    unidad = brackets[0].unit

    def u(x):
        return float(c_to_f(x)) if unidad == "F" else float(x)

    obs_u = None
    if observado_decimas is not None and plazo == 0:
        from ..contracts import qualifying_value
        obs_u = int(qualifying_value(int(observado_decimas), unidad))
    orden = sorted(W.items(), key=lambda kv: -kv[1][1])
    return Prediccion(
        probs=probs, media_c=float(dist_t.mean()), sd_c=float(dist_t.sd()),
        p10=u(dist_t.ppf(0.1)), p50=u(dist_t.ppf(0.5)), p90=u(dist_t.ppf(0.9)), plazo=plazo,
        observado=obs_u, observado_decimas=observado_decimas if plazo == 0 else None,
        modelos=[f"{m}:{round(100 * w / sw)}%" for m, (b, w) in orden[:5]], n_miembros=len(W),
        sesgo_c=float(sum(w * b for m, (b, w) in W.items()) / sw), rmse_c=float(sd), escala=escala,
    )
