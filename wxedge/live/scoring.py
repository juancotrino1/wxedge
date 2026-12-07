"""Puntuación de predicciones registradas frente al resultado y frente al mercado."""
from __future__ import annotations

import math

import numpy as np

from .config import DATA
from .store import agregar_jsonl, leer_jsonl

EPS = 1e-4
REGISTROS = ("pred_vispera", "pred_mediodia")


def _ganador(r: dict) -> tuple[str | None, str | None]:
    ofi = r.get("resultado_oficial")
    if ofi and ofi.get("label"):
        return ofi["label"], "polymarket"
    met = r.get("resultado_metar")
    if met and met.get("label") and met.get("final"):
        return met["label"], "metar"
    return None, None


def _mercado_norm(vals: list) -> np.ndarray | None:
    if not vals or any(v is None for v in vals):
        return None
    m = np.clip(np.asarray(vals, dtype=float), EPS, 1.0)
    return m / m.sum()


def puntuar_evento(r: dict) -> bool:
    """Agrega o actualiza r['puntaje'][registro]. Devuelve True si cambió algo."""
    label, fuente = _ganador(r)
    if label is None or label not in r.get("labels", []):
        return False
    idx = r["labels"].index(label)
    cambio = False
    r.setdefault("puntaje", {})
    for clave in REGISTROS:
        snap = r.get(clave)
        if not snap or not snap.get("q"):
            continue
        prev = r["puntaje"].get(clave)
        if prev and prev.get("fuente") == fuente and prev.get("ganador") == label:
            continue
        q = np.asarray([0.0 if x is None else x for x in snap["q"]], dtype=float)
        q = q / q.sum() if q.sum() > 0 else q
        onehot = np.zeros_like(q)
        onehot[idx] = 1.0
        m = _mercado_norm(snap.get("mercado"))
        res = {
            "ganador": label, "fuente": fuente, "plazo": snap.get("plazo"), "ts": snap.get("ts"),
            "top_modelo": r["labels"][int(np.argmax(q))], "q_top": round(float(q.max()), 4),
            "q_ganador": round(float(q[idx]), 4),
            "acierto_modelo": bool(int(np.argmax(q)) == idx),
            "log_modelo": round(-math.log(max(q[idx], EPS)), 4),
            "brier_modelo": round(float(np.sum((q - onehot) ** 2)), 4),
        }
        if m is not None:
            res.update({
                "top_mercado": r["labels"][int(np.argmax(m))], "p_top_mercado": round(float(m.max()), 4),
                "p_ganador_mercado": round(float(m[idx]), 4),
                "acierto_mercado": bool(int(np.argmax(m)) == idx),
                "log_mercado": round(-math.log(max(m[idx], EPS)), 4),
                "brier_mercado": round(float(np.sum((m - onehot) ** 2)), 4),
            })
        r["puntaje"][clave] = res
        cambio = True
        if fuente == "polymarket":
            agregar_jsonl(DATA / "historial" / "puntajes.jsonl", [{
                "evento": r["id"], "registro": clave, "icao": r.get("icao"), "tipo": r.get("tipo"),
                "fecha": r.get("fecha"), "q": snap["q"], "mercado": snap.get("mercado"), "idx": idx, **res}])
    return cambio


def _ece(probs: list[np.ndarray], idxs: list[int], bins: int = 10) -> float | None:
    if not probs:
        return None
    p = np.concatenate(probs)
    y = np.concatenate([np.eye(len(q))[i] for q, i in zip(probs, idxs)])
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for k in range(bins):
        sel = b == k
        if sel.any():
            e += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(e)


def estadisticas_segmento(eventos_reg: dict, clave: str, n_boot: int = 2000) -> dict:
    """Modelo vs mercado con resultados oficiales: diferencia de log score e IC por bootstrap."""
    filas = [x for x in leer_jsonl(DATA / "historial" / "puntajes.jsonl") if x.get("registro") == clave]
    vistos = set()
    unicas = []
    for x in reversed(filas):  # la última puntuación de cada evento manda
        if x["evento"] in vistos:
            continue
        vistos.add(x["evento"])
        unicas.append(x)
    con_mercado = [x for x in unicas if x.get("log_mercado") is not None]
    out = {"n": len(con_mercado), "n_total": len(unicas)}
    if unicas:
        out["aciertos_modelo"] = round(float(np.mean([x["acierto_modelo"] for x in unicas])), 4)
        out["log_modelo"] = round(float(np.mean([x["log_modelo"] for x in unicas])), 4)
        probs = [np.asarray([0.0 if v is None else v for v in x["q"]], dtype=float) for x in unicas]
        out["ece"] = round(_ece([q / q.sum() for q in probs], [x["idx"] for x in unicas]), 4)
    if con_mercado:
        d = np.asarray([x["log_modelo"] - x["log_mercado"] for x in con_mercado])
        out["aciertos_mercado"] = round(float(np.mean([x["acierto_mercado"] for x in con_mercado])), 4)
        out["log_mercado"] = round(float(np.mean([x["log_mercado"] for x in con_mercado])), 4)
        out["dif_log"] = round(float(d.mean()), 4)
        if d.size >= 5:
            rng = np.random.default_rng(0)
            bs = rng.choice(d, size=(n_boot, d.size), replace=True).mean(axis=1)
            out["ic_inf"], out["ic_sup"] = (round(float(v), 4) for v in np.quantile(bs, [0.025, 0.975]))
    out["validado"] = bool(out.get("n", 0) >= 60 and out.get("ic_sup") is not None and out["ic_sup"] < 0
                           and out.get("ece") is not None and out["ece"] <= 0.05)
    return out
