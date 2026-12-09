"""Genera site/data.json para el tablero (GitHub Pages)."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np

from ..contracts import c_to_f
from .config import MODEL_VERSION, PARAMS, SITE
from .store import escribir_json, leer_json, leer_jsonl
from .config import DATA


def _u(c, unidad):
    if c is None:
        return None
    return round(float(c_to_f(c)) if unidad == "F" else float(c), 2)


def _evento(c, eid, d) -> dict:
    e, pred, snap = d["evento"], d["pred"], d["snap"]
    evals = {(f["mercado"], f["lado"]): f for f in d.get("evaluaciones", [])}
    filas = []
    for i, m in enumerate(e.mercados):
        y, n = evals.get((m.id, "YES"), {}), evals.get((m.id, "NO"), {})
        filas.append({
            "label": m.label, "q": snap["q"][i], "mercado": snap["mercado"][i], "bid": snap["bid"][i],
            "ask": snap["ask"][i], "ev_yes": y.get("ev_neto"), "ev_no": n.get("ev_neto"),
            "nivel_yes": y.get("nivel"), "nivel_no": n.get("nivel"),
        })
    q = np.asarray([0 if x is None else x for x in snap["q"]], dtype=float)
    mk = [x for x in snap["mercado"]]
    top_m = int(np.argmax([(-1 if x is None else x) for x in mk])) if any(x is not None for x in mk) else None
    horas = (d["fin"] - c.ahora).total_seconds() / 3600
    return {
        "id": eid, "titulo": e.titulo, "ciudad": e.ciudad, "icao": e.icao, "tipo": e.tipo,
        "fecha": e.fecha.isoformat(), "unidad": e.unidad, "plazo": pred.plazo,
        "horas_al_cierre": round(horas, 2), "en_curso": c.ahora >= d["inicio"],
        "volumen": round(e.volumen), "liquidez": round(e.liquidez),
        "obs": pred.observado, "media": _u(pred.media_c, e.unidad),
        "p10": snap["p10"], "p50": snap["p50"], "p90": snap["p90"],
        "sesgo_c": snap["sesgo"], "rmse_c": snap["rmse"], "modelos": pred.modelos, "miembros": pred.n_miembros,
        "version": d.get("version"),
        "error_actual_c": snap.get("error_actual"),
        "dif_mediana_c": None if d.get("dif_mediana_c") is None else round(d["dif_mediana_c"], 2),
        "calibrada": bool((c.calib.get(e.icao, {}).get(e.tipo) or {}).get("n")),
        "top_modelo": e.mercados[int(np.argmax(q))].label, "q_top": round(float(q.max()), 4),
        "top_mercado": e.mercados[top_m].label if top_m is not None else None,
        "p_top_mercado": mk[top_m] if top_m is not None else None,
        "brackets": filas,
    }


def _resumen_papel(ops: list[dict]) -> dict:
    cerr = [t for t in ops if t["estado"] == "cerrada"]
    prov = [t for t in ops if t["estado"] == "provisional"]
    abiertas = [t for t in ops if t["estado"] == "abierta"]
    def agg(lst):
        if not lst:
            return {"n": 0}
        pnl = sum(t["pnl"] for t in lst)
        costo = sum(t["costo_total"] for t in lst)
        return {"n": len(lst), "aciertos": sum(bool(t.get("acerto")) for t in lst),
                "tasa_acierto": round(sum(bool(t.get("acerto")) for t in lst) / len(lst), 4),
                "pnl": round(pnl, 2), "costo": round(costo, 2), "roi": round(pnl / costo, 4) if costo else None,
                "ev_esperado": round(sum(t.get("ev_total_usd") or 0 for t in lst), 2),
                "prob_media": round(float(np.mean([t["q"] for t in lst])), 4)}
    return {"abiertas": len(abiertas), "expuesto_usd": round(sum(t["costo_total"] for t in abiertas), 2),
            "ev_abiertas": round(sum(t.get("ev_total_usd") or 0 for t in abiertas), 2),
            "cerradas": agg(cerr), "provisionales": agg(prov), "todas_liquidadas": agg(cerr + prov)}


def _curva(ops: list[dict]) -> list[dict]:
    liq = sorted([t for t in ops if t["estado"] in ("cerrada", "provisional")], key=lambda t: t.get("resuelta") or t.get("cerrada") or "")
    acc, acc_ev, out = 0.0, 0.0, []
    for t in liq:
        acc += t["pnl"]
        acc_ev += t.get("ev_total_usd") or 0.0
        out.append({"ts": t.get("resuelta") or t["cerrada"], "pnl": round(acc, 3), "ev": round(acc_ev, 3), "id": t["id"]})
    return out


def _pasiva(c) -> dict:
    """Estrategia de órdenes límite: posiciones llenadas, órdenes y tasa de llenado."""
    ops = sorted(c.papel_pasivo, key=lambda t: t["abierta"], reverse=True)
    ords = sorted(c.ordenes, key=lambda o: o["creada"], reverse=True)
    cuenta = {k: sum(o["estado"] == k for o in c.ordenes) for k in ("pendiente", "llenada", "cancelada", "vencida")}
    terminadas = cuenta["llenada"] + cuenta["cancelada"] + cuenta["vencida"]
    campos = ("id", "creada", "estado", "evento", "mercado", "label", "lado", "ciudad", "icao", "fecha", "tipo", "unidad",
              "precio", "acciones", "q", "mejor_bid", "mejor_ask", "llenada", "cerrada", "motivo")
    return {"operaciones": ops[:1500], "resumen": _resumen_papel(c.papel_pasivo), "curva": _curva(c.papel_pasivo),
            "ordenes": [{k: o.get(k) for k in campos} for o in ords[:800]], "cuenta": cuenta,
            "tasa_llenado": round(cuenta["llenada"] / terminadas, 4) if terminadas else None,
            "ciclo": c.resumen_ordenes}


def _predicciones(c) -> list[dict]:
    out = []
    hoy = c.ahora.date()
    for eid, r in c.eventos_reg.items():
        f = date.fromisoformat(r["fecha"])
        if f > hoy + timedelta(days=1):
            continue
        v, m = r.get("pred_vispera"), r.get("pred_mediodia")
        if not (v or m or r.get("resultado_metar") or r.get("resultado_oficial")):
            continue
        def top(s):
            if not s or not s.get("q"):
                return None
            q = [0 if x is None else x for x in s["q"]]
            i = int(np.argmax(q))
            mk = s.get("mercado") or []
            j = None
            if mk and any(x is not None for x in mk):
                j = int(np.argmax([-1 if x is None else x for x in mk]))
            return {"label": r["labels"][i], "q": round(q[i], 4), "ts": s.get("ts"),
                    "mercado_label": r["labels"][j] if j is not None else None,
                    "mercado_p": mk[j] if j is not None else None,
                    "q_en_ganador": None, "media": s.get("media"), "p10": s.get("p10"), "p90": s.get("p90")}
        met = r.get("resultado_metar") or {}
        ofi = r.get("resultado_oficial") or {}
        out.append({
            "id": eid, "fecha": r["fecha"], "ciudad": r["ciudad"], "icao": r["icao"], "tipo": r["tipo"],
            "unidad": r["unidad"], "titulo": r["titulo"], "vispera": top(v), "mediodia": top(m),
            "metar": {"valor": met.get("valor"), "label": met.get("label"), "final": met.get("final"),
                      "completo": met.get("completo"), "n": met.get("n"), "hora": met.get("hora_local"),
                      "descartados": met.get("descartados") or [], "valor_con_picos": met.get("valor_con_picos")} if met else None,
            "oficial": ofi.get("label"), "puntaje": r.get("puntaje", {}),
        })
    out.sort(key=lambda x: (x["fecha"], x["ciudad"]), reverse=True)
    return out[:400]


def _ahora(c) -> dict:
    """Entradas candidatas del ciclo con todo lo necesario para decidir, y su estado en el registro."""
    evs = {eid: d["evento"] for eid, d in c.predicciones.items()}
    fin = {eid: d["fin"] for eid, d in c.predicciones.items()}
    out, vig = [], []
    for f in c.senales:
        e = evs.get(f["evento"])
        if e is None:
            continue
        reg = c.registro_senal.get((f["mercado"], f["lado"]), {})
        fila = {
            "clave": f"{f['mercado']}:{f['lado']}", "evento": e.id, "ciudad": e.ciudad, "icao": e.icao, "tipo": e.tipo,
            "fecha": e.fecha.isoformat(), "unidad": e.unidad, "label": f["label"], "lado": f["lado"],
            "precio": f["precio"], "mejor_ask": f["mejor_ask"], "precio_max": f.get("precio_max"),
            "q": f["q"], "p_mercado": f.get("p_mercado"), "ev_neto": f["ev_neto"],
            "ganancia_esperada_usd": f.get("ganancia_esperada_usd"), "profundidad_usd": f["profundidad_usd"],
            "horas_al_cierre": f["horas_al_cierre"], "cierre": fin[e.id].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "nivel": f["nivel"], "razones": f["razones"], "puntaje": f["puntaje"], "primera_vez": f.get("primera_vez"),
            "registro": reg.get("estado"), "registro_id": reg.get("id"), "registro_precio": reg.get("precio"),
            "registro_ts": reg.get("abierta"), "orden": c.registro_orden.get((f["mercado"], f["lado"])),
        }
        (out if f["nivel"].startswith("candidata") else vig).append(fila)
    out.sort(key=lambda x: -x["puntaje"])
    vig.sort(key=lambda x: -x["puntaje"])
    return {"entradas": out, "vigilar": vig[:40], "caja": round(c.caja(), 2), "caja_pasiva": round(c.caja(pasiva=True), 2)}


def _capital(c) -> dict:
    serie = leer_jsonl(DATA / "estado" / "capital.jsonl")
    if len(serie) > 1500:  # puntos antiguos: uno por hora
        viejos, recientes = serie[:-700], serie[-700:]
        horas, compacta = set(), []
        for p in viejos:
            h = p["ts"][:13]
            if h not in horas:
                horas.add(h)
                compacta.append(p)
        serie = compacta + recientes
    def caida(puntos):
        dd, pico = 0.0, PARAMS.capital_inicial
        for p in puntos:
            v = PARAMS.capital_inicial + p["pnl_realizado"]  # caída sobre lo ya resuelto
            pico = max(pico, v)
            dd = min(dd, v - pico)
        return {"caida_max_usd": round(dd, 2), "caida_max_pct": round(dd / PARAMS.capital_inicial, 4)}

    actual = c.punto_capital or (serie[-1] if serie else None)
    pas = [p["pasiva"] for p in serie if p.get("pasiva")]
    fila = lambda p: {"ts": p["ts"], "capital": p["capital"], "realizado": round(PARAMS.capital_inicial + p["pnl_realizado"], 2),
                      "abiertas": p["n_abiertas"],
                      **({"capital_p": p["pasiva"]["capital"], "realizado_p": round(PARAMS.capital_inicial + p["pasiva"]["pnl_realizado"], 2)}
                         if p.get("pasiva") else {})}
    return {"inicial": PARAMS.capital_inicial, "stake": PARAMS.stake_usd, "actual": actual, **caida(serie),
            "pasiva": {"actual": (actual or {}).get("pasiva"), **caida(pas)},
            "serie": [fila(p) for p in serie]}


def _validacion(c, segs: dict) -> dict:
    """Semáforo: ¿hay evidencia suficiente para decir que el modelo le gana al mercado?"""
    desde_s = (leer_json(DATA / "estado" / "inicio.json", {}) or {}).get("desde")
    desde = datetime.fromisoformat(desde_s.replace("Z", "+00:00")) if desde_s else None
    dias = (c.ahora - desde).total_seconds() / 86400 if desde else 0.0
    cerradas = [t for t in c.papel if t["estado"] == "cerrada" and t.get("costo_total")]
    n_ops = len(cerradas)
    roi = lo = hi = None
    if n_ops:
        pnl = np.asarray([t["pnl"] for t in cerradas]); costo = np.asarray([t["costo_total"] for t in cerradas])
        roi = float(pnl.sum() / costo.sum())
        if n_ops >= 10:
            rng = np.random.default_rng(1)
            idx = rng.integers(0, n_ops, size=(2000, n_ops))
            bs = pnl[idx].sum(axis=1) / costo[idx].sum(axis=1)
            lo, hi = (float(x) for x in np.quantile(bs, [0.025, 0.975]))
    sv = segs.get("pred_vispera", {}) or {}
    n_ev, ic_sup, ece = sv.get("n", 0) or 0, sv.get("ic_sup"), sv.get("ece")

    def estado(ok, suficiente):
        return "ok" if ok else ("no" if suficiente else "progreso")

    crit = [
        {"texto": "Eventos con resultado oficial para comparar con el mercado", "valor": n_ev, "meta": 60,
         "estado": estado(n_ev >= 60, True if n_ev >= 60 else False)},
        {"texto": "El modelo puntúa mejor que el mercado (intervalo de confianza del 95 % por debajo de cero)",
         "valor": sv.get("dif_log"), "ic": [sv.get("ic_inf"), ic_sup],
         "estado": estado(ic_sup is not None and ic_sup < 0, n_ev >= 60)},
        {"texto": "Probabilidades bien calibradas (error de calibración ≤ 0,05)", "valor": ece,
         "estado": estado(ece is not None and ece <= 0.05 and n_ev >= 30, n_ev >= 60)},
        {"texto": "Entradas en papel cerradas con resultado oficial", "valor": n_ops, "meta": 200,
         "estado": estado(n_ops >= 200, n_ops >= 200)},
        {"texto": "Ganancia en papel positiva (intervalo de confianza del 95 % por encima de cero)", "valor": roi,
         "ic": [lo, hi], "estado": estado(lo is not None and lo > 0 and n_ops >= 200, n_ops >= 200)},
        {"texto": "Semanas de datos, para cubrir distintos tipos de tiempo", "valor": round(dias / 7, 2), "meta": 4,
         "estado": estado(dias >= 28, dias >= 28)},
    ]
    verdes = sum(x["estado"] == "ok" for x in crit)
    return {"criterios": crit, "verdes": verdes, "total": len(crit), "desde": desde_s,
            "veredicto": "Ventaja demostrada en papel: si decides arriesgar, empieza con montos pequeños"
            if verdes == len(crit) else "No arriesgar dinero todavía"}


def construir(c) -> dict:
    from .scoring import estadisticas_segmento
    eventos = [_evento(c, eid, d) for eid, d in c.predicciones.items()]
    eventos.sort(key=lambda x: (x["fecha"], -x["volumen"]))
    ops = sorted(c.papel, key=lambda t: t["abierta"], reverse=True)
    segs = c.seg_stats or {k: estadisticas_segmento(c.eventos_reg, k) for k in ("pred_vispera", "pred_mediodia")}
    hist = leer_json(DATA / "estado" / "salud.json", []) or []
    salud = {k: v for k, v in c.salud.items() if k != "errores"}
    salud["errores"] = [{"etapa": e["etapa"], "error": e["error"]} for e in c.salud.get("errores", [])]
    estaciones = {}
    for k, st in c.estaciones.items():
        cal = c.calib.get(k, {})
        estaciones[k] = {"nombre": st.get("nombre"), "pais": st.get("pais"), "tz": st.get("tz"),
                         "escala": st.get("escala"), "ultimo_metar": st.get("ultimo_metar"),
                         "modelada": k in c.modeladas,
                         "calibracion": {t: cal.get(t) for t in ("max", "min") if cal.get(t)},
                         "calibrada": cal.get("fecha")}
    data = {
        "generado": c.salud["inicio"], "version": MODEL_VERSION,
        "salud": salud,
        "historial": [{"inicio": h.get("inicio"), "duracion_s": h.get("duracion_s"),
                       "ok": all(e.get("ok") for e in h.get("etapas", {}).values()),
                       "polymarket": h.get("polymarket_accesible")} for h in hist[-96:]] +
                     [{"inicio": c.salud["inicio"], "duracion_s": c.salud.get("duracion_s"),
                       "ok": all(e.get("ok") for e in c.salud["etapas"].values()),
                       "polymarket": c.salud.get("polymarket_accesible")}],
        "eventos": eventos,
        "senales": c.senales[:200],
        "papel": {"operaciones": ops[:1500], "resumen": _resumen_papel(c.papel), "curva": _curva(c.papel),
                  "pasiva": _pasiva(c)},
        "ahora": _ahora(c),
        "registro_desde": (leer_json(DATA / "estado" / "inicio.json", {}) or {}).get("desde"),
        "capital": _capital(c),
        "predicciones": _predicciones(c),
        "segmentos": segs,
        "validacion": _validacion(c, segs),
        "backtest": leer_json(DATA / "backtest" / "resumen.json", None),
        "estaciones": estaciones,
        "parametros": {"stake_usd": PARAMS.stake_usd, "fee_rate": PARAMS.fee_rate, "capital_inicial": PARAMS.capital_inicial,
                       "n_eff_margen": PARAMS.n_eff_margen, "max_estaciones": PARAMS.max_estaciones,
                       "modelos": list(PARAMS.ens_modelos), "min_ev_neto": 0.03, "max_spread": 0.10,
                       "min_profundidad_usd": 50, "min_horas": 1},
    }
    escribir_json(SITE / "data.json", data)
    return {"eventos": len(eventos), "senales": len(data["senales"]), "operaciones": len(ops)}
