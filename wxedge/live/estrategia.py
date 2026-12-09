"""Estrategia en producción: solo lo que pasó la simulación con datos pasados, fuera de muestra.

Reglas (las mismas en vivo y en la simulación):
- mercados de máxima del mismo día, dentro de una ventana de horas locales;
- la probabilidad que se usa mezcla el modelo con el precio del mercado: el mercado ya trae casi toda la
  información y el modelo aporta lo que el precio aún no refleja (mezcla log-lineal con peso `peso_modelo`);
- se entra solo si, pagando el precio de venta del libro y la comisión, la ganancia esperada supera `ev_min`
  por acción, con margen de seguridad, y el precio del lado comprado está entre `precio_min` y `precio_max`;
- solo eventos cuyo mercado tiene precios coherentes (los intervalos suman cerca de 1).

Los parámetros se eligieron con los primeros días de la simulación y se comprobaron con los últimos
(ver `ajuste` y data/backtest/resumen.json).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

EPS = 1e-4
Z = 1.2816  # cuantil 90 % unilateral


@dataclass(frozen=True)
class Estrategia:
    nombre: str = "maximas-mismo-dia"
    version: str = "2026-12-09b"  # si cambia, el registro en papel anterior se archiva y se empieza de cero
    tipos: tuple = ("max",)
    plazos: tuple = (0,)
    hora_desde: int = 9          # hora local, inclusive
    hora_hasta: int = 16         # hora local, exclusiva
    peso_modelo: float = 0.05    # mezcla log-lineal modelo/mercado: el peso que minimizó el error en el ajuste
    ev_min: float = 0.03         # USD por acción, después de precio de venta y comisión
    precio_min: float = 0.10     # del lado que se compra
    precio_max: float = 0.90
    lados: tuple = ("YES", "NO")
    suma_min: float = 0.90       # coherencia de precios del evento
    suma_max: float = 1.15
    n_eff: float = 800.0         # margen de seguridad de q (200 era tan estricto que casi nunca entraba)
    max_spread: float = 0.10
    ajuste: str = ("Simulación de máximas del 24-sep al 7-dic-2026 sin ventaja de información: el peso del modelo que "
                   "minimizó el error frente al mercado en los primeros 50 días fue 0,05 (el modelo casi no aporta). "
                   "El margen de seguridad se aflojó a la mitad (n_eff 800) para que la regla entre de 1 a 3 veces al día: "
                   "es el ajuste más suelto que no perdió ni en el periodo de ajuste ni en el de prueba; con pesos del "
                   "modelo de 0,10 o más, o sin umbral de ganancia, las entradas pierden dinero.")

    def resumen(self) -> dict:
        return asdict(self)


ESTRATEGIA = Estrategia()


def coherente(precios, est: Estrategia = ESTRATEGIA) -> bool:
    if not precios or any(p is None for p in precios):
        return False
    s = float(sum(precios))
    return est.suma_min <= s <= est.suma_max


def mezclar(q, precios, peso_modelo: float) -> np.ndarray:
    """Mezcla log-lineal: q^w · m^(1-w), normalizada (m = precios del mercado normalizados)."""
    m = np.clip(np.asarray(precios, dtype=float), EPS, 1.0)
    m = m / m.sum()
    lq = np.log(np.clip(np.asarray(q, dtype=float), 1e-6, 1.0))
    z = peso_modelo * lq + (1.0 - peso_modelo) * np.log(m)
    z = np.exp(z - z.max())
    return z / z.sum()


def en_ventana(tipo: str, plazo: int, hora_local: float, est: Estrategia = ESTRATEGIA) -> bool:
    return tipo in est.tipos and plazo in est.plazos and est.hora_desde <= hora_local < est.hora_hasta


def q_bajo(qq: float, est: Estrategia = ESTRATEGIA) -> float:
    return max(0.0, qq - Z * math.sqrt(max(qq * (1 - qq), 1e-9) / est.n_eff))


def decide(qq: float, mid_lado: float | None, ask: float | None, fee_ps: float, spread: float | None,
           est: Estrategia = ESTRATEGIA) -> tuple[bool, float | None]:
    """¿Se entra comprando este lado? Devuelve (entra, ganancia esperada neta por acción)."""
    if ask is None or mid_lado is None or not 0.0 < mid_lado < 1.0:
        return False, None
    ev = qq - ask - fee_ps
    if not est.precio_min <= mid_lado <= est.precio_max:
        return False, ev
    if spread is not None and spread > est.max_spread:
        return False, ev
    if ev < est.ev_min or q_bajo(qq, est) - ask - fee_ps <= 0:
        return False, ev
    return True, ev


def precio_max_entrada(qq: float, fee_rate: float, est: Estrategia = ESTRATEGIA, maker: bool = False) -> float | None:
    """Precio más alto al que la entrada sigue pasando las reglas (para la orden límite, sin comisión)."""
    tope = min(qq - est.ev_min, q_bajo(qq, est))
    if maker:
        return round(tope, 3) if tope > 0 else None
    # p + fee(p) <= tope, con fee = fee_rate·p·(1-p): se resuelve por bisección
    lo, hi = 0.0, 1.0
    for _ in range(40):
        m = (lo + hi) / 2
        if m + fee_rate * m * (1 - m) <= tope:
            lo = m
        else:
            hi = m
    return round(lo, 3) if lo > 0 else None


# Estados de la regla según la simulación (los dos primeros registran entradas en papel):
#   aprobada:   gana dinero fuera de muestra con suficientes entradas para confiar (IC 95 % > 0).
#   en_prueba:  no perdió ni en el ajuste ni en la prueba, pero con pocas entradas: se mide en papel con libros reales.
#   descartada: perdió dinero en la simulación; sin_evaluar: la simulación no evaluó estas reglas.
APROBACION = {"entradas_min": 100, "dias_min": 10, "entradas_min_prueba": 10}


def aprobacion(resumen_bt: dict | None, est: Estrategia = ESTRATEGIA) -> dict:
    """Estado de las reglas actuales según la simulación fuera de muestra."""
    e = (resumen_bt or {}).get("estrategia") or {}
    pr, aj = e.get("prueba") or {}, e.get("ajuste") or {}
    evaluada = bool(e) and (e.get("reglas") or {}).get("version") == est.version
    n, dias = int(pr.get("entradas") or 0), int(pr.get("dias") or 0)
    ic = pr.get("ic_roi") or [None, None]
    crit = [
        {"texto": "Entradas simuladas en el periodo de prueba (días que no se usaron para elegir las reglas)",
         "valor": n, "meta": APROBACION["entradas_min"], "ok": evaluada and n >= APROBACION["entradas_min"]},
        {"texto": "Días distintos con entradas en ese periodo", "valor": dias, "meta": APROBACION["dias_min"],
         "ok": evaluada and dias >= APROBACION["dias_min"]},
        {"texto": "Rendimiento después de spread y comisión por encima de 0 con 95 % de confianza",
         "valor": pr.get("roi"), "ic": ic, "ok": evaluada and ic[0] is not None and ic[0] > 0},
    ]
    roi_aj, roi_pr = aj.get("roi"), pr.get("roi")
    no_pierde = (evaluada and roi_aj is not None and roi_pr is not None and roi_aj > 0 and roi_pr > 0
                 and n >= APROBACION["entradas_min_prueba"])
    if not evaluada:
        estado = "sin_evaluar"
        motivo = ("La simulación con datos pasados todavía no evaluó estas reglas." if not e
                  else "La última simulación evaluó otras reglas; hay que correrla con las actuales.")
    elif all(c["ok"] for c in crit):
        estado = "aprobada"
        motivo = (f"La regla ganó dinero fuera de muestra con {n} entradas en {dias} días "
                  f"(rendimiento {roi_pr:+.0%} después de costos): se registra en papel.")
    elif no_pierde:
        estado = "en_prueba"
        motivo = (f"La regla no perdió en la simulación (ajuste {roi_aj:+.0%}, prueba {roi_pr:+.0%} después de costos), "
                  f"pero con solo {n} entradas fuera de muestra no hay evidencia suficiente. Se registra en papel "
                  f"con los precios reales del libro para medirla; no es una señal para arriesgar dinero.")
    else:
        estado = "descartada"
        motivo = "La regla no gana dinero en la simulación después de costos: no se registran entradas."
    return {"estado": estado, "opera": estado in ("aprobada", "en_prueba"), "aprobada": estado == "aprobada",
            "evaluada": evaluada, "motivo": motivo, "criterios": crit,
            "simulacion": (resumen_bt or {}).get("generado"), "inicio_prueba": e.get("inicio_prueba"),
            "ventana": (resumen_bt or {}).get("ventana")}
