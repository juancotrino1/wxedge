"""Simulación con datos pasados: el modelo frente a los precios de Polymarket en eventos ya resueltos.

Para cada evento resuelto se usa solo lo que se sabía en cada corte:
- precios: historial de precios de Polymarket (CLOB /prices-history), último punto antes del corte;
- pronósticos: Open-Meteo Previous Runs (para cada hora, la corrida de ~24 h antes) y el NBS de NOAA
  emitido al menos 2 h antes del corte;
- calibración: errores de los 45 días anteriores al día del evento (nunca días posteriores);
- observaciones: METAR del archivo de IEM hasta el corte.

Cortes: «víspera» (22:00 hora local del día anterior) y «mediodía» (12:00 hora local del día).
Las entradas se simulan con las mismas reglas del sistema en vivo, al precio de compra estimado
(precio del historial + medio spread típico medido en los libros reales) y con la comisión actual.

Uso: python -m wxedge.live backtest [--dias 60] [--hasta AAAA-MM-DD] [--solo-simular] [--presupuesto-min 230]
"""
from __future__ import annotations

import bisect
import concurrent.futures as cf
import csv
import gzip
import io
import json
import math
import re
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .. import ev as evm
from ..contracts import bracket_index, parse_bracket
from . import model, obs, polymarket, weather
from .config import CLOB, DATA, GAMMA, IEM_ASOS, MODEL_VERSION, OM_PREVIOUS, PARAMS, ROOT, TAG_DAILY_TEMPERATURE
from .http import Http, HttpError
from .store import escribir_json, leer_json

CACHE = ROOT / ".cache" / "backtest"
SALIDA = DATA / "backtest"
CORTES = (("vispera", -1, 22), ("manana", 0, 9), ("mediodia", 0, 12), ("tarde", 0, 15))  # (nombre, días, hora local)
RETRASO_METAR = timedelta(minutes=5)  # un METAR tarda unos minutos en publicarse
EPS = 1e-4
Z = 1.2816
TRAMO = 30  # días por descarga de series largas (los tramos pasados se guardan y no se vuelven a pedir)
MODELOS = tuple(dict.fromkeys(PARAMS.det_modelos + PARAMS.calib_modelos))


def iso(d: datetime) -> str:
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _leer(p: Path):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _guardar(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(p)


def _tramos(desde: date, hasta: date):
    a = date.fromordinal(desde.toordinal() // TRAMO * TRAMO)
    while a <= hasta:
        b = a + timedelta(days=TRAMO - 1)
        yield a, b
        a = b + timedelta(days=1)


def cortes_utc(fecha: date, tz: str) -> dict[str, datetime]:
    z = ZoneInfo(tz)
    out = {}
    for k, dd, hh in CORTES:
        d = fecha + timedelta(days=dd)
        out[k] = datetime(d.year, d.month, d.day, hh, tzinfo=z).astimezone(timezone.utc)
    return out


# ============================================================================== descargas


def eventos_del_dia(http: Http, dia: date, hoy: date) -> list[dict]:
    """Eventos de temperatura del día `dia` ya cerrados, con su resultado oficial."""
    f = CACHE / "eventos" / f"{dia.isoformat()}.json"
    if (v := _leer(f)) is not None:
        return v
    out, offset = [], 0
    while True:
        res = http.get(f"{GAMMA}/events", params={
            "tag_id": TAG_DAILY_TEMPERATURE, "closed": "true", "limit": 100, "offset": offset, "order": "id", "ascending": "true",
            "end_date_min": f"{dia.isoformat()}T00:00:00Z", "end_date_max": f"{(dia + timedelta(days=1)).isoformat()}T00:00:00Z"},
            timeout=120)
        res = res or []
        for raw in res:
            e = polymarket.parse_evento(raw)
            if e is None or e.fecha != dia or not e.icao:
                continue
            ofi = polymarket.resultado_oficial(raw)
            out.append({"id": e.id, "slug": e.slug, "ciudad": e.ciudad, "icao": e.icao, "fecha": dia.isoformat(),
                        "tipo": e.tipo, "unidad": e.unidad, "labels": [m.label for m in e.mercados],
                        "tokens": [m.token_yes for m in e.mercados], "ganador": ofi["label"] if ofi else None,
                        "fuente": e.fuente, "volumen": e.volumen, "avisos": e.avisos[:3]})
        if len(res) < 100:
            break
        offset += 100
    if dia < hoy - timedelta(days=1):
        _guardar(f, out)
    return out


def tipo_fuente(url: str) -> str:
    u = (url or "").lower()
    if "aviationweather" in u:
        return "aviationweather"
    if "weather.gov" in u:
        return "weather.gov"
    if "wunderground" in u:
        return "wunderground"
    return "otra"


_local = threading.local()


def _http_hilo() -> Http:
    if not hasattr(_local, "http"):
        _local.http = Http(timeout=30, retries=4)
    return _local.http


def precios_evento(ev: dict, cortes: dict[str, datetime], http: Http | None = None) -> dict | None:
    """Precio de cada intervalo (Sí) en el último punto del historial antes de cada corte, con su hora.

    Se pide a resolución de 10 minutos: el modelo solo puede usar lo publicado antes de la hora de esos precios,
    porque si no compararía su información de las 12:00 con un precio de las 11:00.
    """
    f = CACHE / "precios10" / f"{ev['id']}.json"
    if (v := _leer(f)) is not None:
        return v
    http = http or _http_hilo()
    t0 = int((min(cortes.values()) - timedelta(hours=2)).timestamp())
    t1 = int(max(cortes.values()).timestamp())
    out = {"p": {k: [] for k in cortes}, "t": {k: [] for k in cortes}}
    for tok in ev["tokens"]:
        pts = []
        if tok:
            res = http.get(f"{CLOB}/prices-history", params={"market": tok, "startTs": t0, "endTs": t1, "fidelity": 10})
            pts = sorted((int(x["t"]), float(x["p"])) for x in (res or {}).get("history", []) if x.get("p") is not None)
        ts = [t for t, _ in pts]
        for k, c in cortes.items():
            i = bisect.bisect_right(ts, int(c.timestamp())) - 1
            out["p"][k].append(pts[i][1] if i >= 0 else None)
            out["t"][k].append(pts[i][0] if i >= 0 else None)
    _guardar(f, out)
    return out


def _previous_tramo(http: Http, st: dict, a: date, b: date) -> dict:
    res = http.get(OM_PREVIOUS, params={
        "latitude": f"{st['lat']:.4f}", "longitude": f"{st['lon']:.4f}",
        "hourly": "temperature_2m_previous_day1,temperature_2m_previous_day2",
        "models": ",".join(MODELOS), "timezone": "GMT", "start_date": a.isoformat(), "end_date": b.isoformat()}, timeout=120)
    h = (res or {}).get("hourly") or {}
    t = [int(datetime.fromisoformat(x).replace(tzinfo=timezone.utc).timestamp()) for x in h.get("time", [])]
    out = {"t": t, "d1": {}, "d2": {}}
    for k, v in h.items():
        m = re.match(r"^temperature_2m_previous_day([12])_(.+)$", k)
        if m and len(v) == len(t):
            out[f"d{m.group(1)}"][m.group(2)] = [None if x is None else round(float(x), 2) for x in v]
    return out


def _metar_tramo(http: Http, icao: str, a: date, b: date) -> list[list[str]]:
    return weather.metar_iem_filas(http, icao, a, b + timedelta(days=1), timeout=180)


def _nbs_tramo(http: Http, icao: str, a: date, b: date) -> list[list]:
    desde = datetime(a.year, a.month, a.day, tzinfo=timezone.utc) - timedelta(days=2)
    hasta = datetime(b.year, b.month, b.day, tzinfo=timezone.utc) + timedelta(days=1)
    filas = weather.nbs_iem(http, icao, desde, hasta)
    return [[iso(f["runtime"]), iso(f["ftime"]), f["txn"], f["xnd"]] for f in filas]


CARPETA = {"prev": "prev", "metar": "metar2", "nbs": "nbs"}  # metar2: con los informes de media hora


def datos_estacion(http: Http, icao: str, st: dict, desde: date, hasta: date, hoy: date, es_eeuu: bool) -> dict:
    """Pronósticos pasados, METAR y NBS de la estación, por tramos de 30 días (los tramos cerrados se guardan)."""
    out = {"prev": {"t": [], "d1": {}, "d2": {}}, "metar": [], "nbs": [], "errores": []}
    for a, b0 in _tramos(desde, hasta):
        b = min(b0, hasta)  # Open-Meteo rechaza fechas futuras lejanas
        cerrado = b0 < hoy - timedelta(days=2)
        for clave, fn, aplica in (("prev", lambda: _previous_tramo(http, st, a, b), True),
                                  ("metar", lambda: _metar_tramo(http, icao, a, b), True),
                                  ("nbs", lambda: _nbs_tramo(http, icao, a, b), es_eeuu)):
            if not aplica:
                continue
            f = CACHE / CARPETA[clave] / icao / f"{a.isoformat()}.json"
            v = _leer(f) if cerrado else None
            if v is None:
                try:
                    v = fn()
                except (HttpError, ValueError, KeyError) as e:
                    out["errores"].append(f"{clave} {icao} {a}: {e}")
                    continue
                if cerrado:
                    _guardar(f, v)
            if clave == "prev":
                P = out["prev"]
                n0, n1 = len(P["t"]), len(v["t"])
                P["t"] += v["t"]
                for k in ("d1", "d2"):
                    for m in set(P[k]) | set(v[k]):
                        P[k].setdefault(m, [None] * n0)
                        P[k][m] += v[k].get(m) or [None] * n1
            else:
                out[clave] += v
    return out


# ============================================================================== simulación


def tabla_spreads() -> list[list[float]]:
    """Medio spread mediano según lo lejos que está el precio de 0 o 1, medido en los libros guardados en vivo."""
    bordes = [0.01, 0.03, 0.06, 0.10, 0.20, 0.35, 0.501]
    cubos = {e: [] for e in bordes}
    for f in sorted((DATA / "libros").glob("*/*.jsonl")):
        for linea in open(f, encoding="utf-8"):
            try:
                x = json.loads(linea)
            except ValueError:
                continue
            if "campos" not in x or "libros" not in x:
                continue  # formato antiguo
            i = {c: j for j, c in enumerate(x["campos"])}
            for r in x["libros"]:
                b, a = r[i["bid"]], r[i["ask"]]
                if b is None or a is None or a <= b:
                    continue
                k = min((a + b) / 2, 1 - (a + b) / 2)
                for e in bordes:
                    if k < e:
                        cubos[e].append((a - b) / 2)
                        break
    return [[e, round(float(np.median(v)), 4) if len(v) >= 20 else 0.01, len(v)] for e, v in cubos.items()]


def medio_spread(tabla: list[list[float]], precio: float) -> float:
    k = min(precio, 1 - precio)
    for e, h, _ in tabla:
        if k < e:
            return h
    return tabla[-1][1]


def _logit(x: float) -> float:
    x = min(max(x, 1e-4), 1 - 1e-4)
    return math.log(x / (1 - x))


class Estacion:
    """Datos de una estación listos para simular (METAR ordenados, extremos diarios, calibraciones por día)."""

    def __init__(self, icao: str, st: dict, datos: dict):
        self.icao, self.st, self.tz = icao, st, st["tz"]
        prev = datos["prev"]
        self.prev = {"t": prev["t"], "d1": {m: [np.nan if x is None else x for x in s] for m, s in prev["d1"].items()},
                     "d2": {m: [np.nan if x is None else x for x in s] for m, s in prev["d2"].items()}}
        self.det = {"t": self.prev["t"], "modelos": self.prev["d1"]}
        filas = list({(v, r): None for v, r in datos["metar"]})
        lst = weather.obs_de_filas([list(x) for x in filas])
        self.metar = lst
        self.t_metar = [o.obs_time_utc.timestamp() for o in lst]
        self.nbs = [{"runtime": datetime.fromisoformat(r[0].replace("Z", "+00:00")),
                     "ftime": datetime.fromisoformat(r[1].replace("Z", "+00:00")), "txn": r[2], "xnd": r[3]}
                    for r in datos.get("nbs") or []]
        rut = [o for o in lst if o.report_type != "SPECI"]
        frac = sum(o.temp_tenths_c is not None for o in rut) / len(rut) if rut else 1.0
        self.escala = "tenths" if frac >= 0.5 else "whole"
        self.ambiguedad = 0.10 + (0.15 if 0.2 < frac < 0.8 else 0.0)
        self.diarios: dict[date, dict] = {}
        self._cal: dict[date, dict] = {}

    def obs_cerca(self, a: datetime, b: datetime) -> list:
        i = bisect.bisect_left(self.t_metar, (a - timedelta(hours=6)).timestamp())
        j = bisect.bisect_right(self.t_metar, (b + timedelta(hours=6)).timestamp())
        return self.metar[i:j]

    def dia_local(self, dia: date) -> tuple[datetime, datetime]:
        ini = datetime(dia.year, dia.month, dia.day, tzinfo=ZoneInfo(self.tz))
        return ini.astimezone(timezone.utc), (ini + timedelta(days=1)).astimezone(timezone.utc)

    def extremos_completos(self, dia: date) -> dict:
        if dia not in self.diarios:
            ini, fin = self.dia_local(dia)
            cerca = self.obs_cerca(ini, fin)
            vals = {}
            for tipo in ("max", "min"):
                ex = obs.extremo_del_dia(cerca, self.tz, dia, "C", tipo)
                if ex["completo"] and ex["decimas"] is not None:
                    vals[tipo] = ex["decimas"] / 10.0
            self.diarios[dia] = vals
        return self.diarios[dia]

    def calibracion(self, dia: date) -> dict:
        """Calibración v1 con los 45 días anteriores a `dia` (sin mirar `dia` ni después).

        Para el corte de la víspera se pide la del día anterior al evento: a las 22:00 ese día aún no terminó.
        """
        if dia not in self._cal:
            sub = {}
            for k in range(1, PARAMS.calib_dias + 1):
                d = dia - timedelta(days=k)
                v = self.extremos_completos(d)
                if v:
                    sub[d] = v
            try:
                self._cal[dia] = model.calibrar_v1(self.prev, sub, self.tz, self.nbs or None) if len(sub) >= 8 else {}
            except Exception:  # noqa: BLE001 — una estación con datos raros no debe tumbar la simulación
                self._cal[dia] = {}
        return self._cal[dia]


def simular_evento(est: Estacion, ev: dict, precios: dict, spreads: list, fee: evm.FeeModel) -> list[dict]:
    """Predicción, puntaje y entradas simuladas del evento en cada corte."""
    dia = date.fromisoformat(ev["fecha"])
    tipo, unidad, labels = ev["tipo"], ev["unidad"], ev["labels"]
    brackets = [parse_bracket(x) for x in labels]
    idx = labels.index(ev["ganador"])
    ini, fin = est.dia_local(dia)
    cerca = est.obs_cerca(ini, fin)
    ex_dia = obs.extremo_del_dia(cerca, est.tz, dia, unidad, tipo)
    metar_label = None
    if ex_dia["completo"] and ex_dia["valor"] is not None:
        try:
            metar_label = labels[bracket_index(brackets, int(ex_dia["valor"]))]
        except (ValueError, IndexError):
            metar_label = None
    filas = []
    for corte, ahora in cortes_utc(dia, est.tz).items():
        # solo días completos antes del corte: la víspera aún no termina el día anterior
        cal = est.calibracion(dia if ahora >= ini else dia - timedelta(days=1))
        c_tipo = cal.get(tipo) or {}
        calibrada = (c_tipo.get("blend", {}).get("n1") or 0) >= PARAMS.min_dias_calibracion
        base = {"evento": ev["id"], "icao": est.icao, "ciudad": ev["ciudad"], "fecha": ev["fecha"], "tipo": tipo,
                "corte": corte, "fuente": tipo_fuente(ev["fuente"]), "ganador": ev["ganador"], "metar": metar_label}
        p = (precios or {}).get("p", {}).get(corte)
        tp = (precios or {}).get("t", {}).get(corte)
        if not p or any(x is None for x in p) or not tp or any(t is None for t in tp):
            filas.append({**base, "estado": "sin_precio"})
            continue
        edad_min = (ahora.timestamp() - min(tp)) / 60
        if edad_min > 60:
            filas.append({**base, "estado": "precio_viejo", "edad_min": round(edad_min)})
            continue
        # el modelo usa solo lo publicado antes del precio más viejo del evento (sin ventaja de información)
        ahora = datetime.fromtimestamp(min(tp), tz=timezone.utc) - RETRASO_METAR
        base["edad_min"] = round(edad_min, 1)
        # Un intervalo sin órdenes aparece a 0,5 en el historial: si los precios no suman cerca de 1, el
        # mercado no era negociable en ese momento y compararse con él no dice nada.
        suma = float(sum(p))
        if not 0.9 <= suma <= 1.15:
            filas.append({**base, "estado": "precio_incoherente", "suma": round(suma, 3)})
            continue
        ext_det = {m: weather.extremo_det(est.det, m, ini, fin, tipo) for m in est.det["modelos"]}
        if est.nbs:
            nb = weather.nbs_para(est.nbs, dia, tipo, emitido_antes=ahora - timedelta(hours=2))
            if nb is not None:
                ext_det["NBS"] = nb[0]
        obs_dec = ext_r = val_a = t_obs = None
        if ahora >= ini:
            ex = obs.extremo_del_dia(cerca, est.tz, dia, unidad, tipo, hasta=ahora)
            obs_dec = ex["decimas"]
            ext_r = {m: weather.extremo_det(est.det, m, ini, fin, tipo, desde_utc=ahora) for m in est.det["modelos"]}
            rut = [o for o in cerca if o.report_type != "SPECI" and o.value_tenths is not None
                   and ahora - timedelta(hours=3) < o.obs_time_utc <= ahora]
            if rut:
                ult = max(rut, key=lambda o: o.obs_time_utc)
                t_obs = ult.value_tenths / 10.0
                val_a = {m: weather.valor_det(est.det, m, ult.obs_time_utc) for m in est.det["modelos"]}
        try:
            pred = model.predecir_v1(tipo, brackets, est.tz, dia, ahora, ext_det, {"v1": cal}, est.escala,
                                     None, obs_dec, ext_r, val_a, t_obs)
        except Exception:  # noqa: BLE001
            pred = None
        if pred is None:
            filas.append({**base, "estado": "sin_modelo"})
            continue
        q = np.asarray(pred.probs, dtype=float)
        q = q / q.sum() if q.sum() > 0 else q
        m = np.clip(np.asarray(p, dtype=float), EPS, 1.0)
        m = m / m.sum()
        onehot = np.zeros_like(q)
        onehot[idx] = 1.0
        fila = {**base, "estado": "ok", "plazo": pred.plazo, "q": [round(float(x), 4) for x in q],
                "mercado": [round(float(x), 4) for x in p], "idx": idx,
                "log_modelo": round(-math.log(max(q[idx], EPS)), 4), "log_mercado": round(-math.log(max(m[idx], EPS)), 4),
                "brier_modelo": round(float(np.sum((q - onehot) ** 2)), 4), "brier_mercado": round(float(np.sum((m - onehot) ** 2)), 4),
                "acierto_modelo": bool(int(np.argmax(q)) == idx), "acierto_mercado": bool(int(np.argmax(m)) == idx),
                "calibrada": calibrada, "sd": round(pred.sd_c, 3), "entradas": []}
        # entradas con las reglas en vivo (compra inmediata, $10, precio estimado = historial + medio spread)
        horas = (fin - ahora).total_seconds() / 3600
        m_mod = model.mediana_intervalos(brackets, list(q))
        m_mer = model.mediana_intervalos(brackets, p)
        dif_c = None if m_mod is None or m_mer is None else (m_mod - m_mer) * (5 / 9 if unidad == "F" else 1.0)
        lejos = dif_c is not None and abs(dif_c) > PARAMS.max_dif_mediana_rmse * max(pred.rmse_c, 0.5)
        for i in range(len(labels)):
            for lado in ("YES", "NO"):
                qq = float(q[i]) if lado == "YES" else 1.0 - float(q[i])
                mid = float(p[i]) if lado == "YES" else 1.0 - float(p[i])
                if not 0.0 < mid < 1.0:
                    continue
                h = medio_spread(spreads, mid)
                ask, bid = min(0.999, round(mid + h, 4)), max(0.001, round(mid - h, 4))
                if ask <= bid:
                    continue
                q_bajo = max(0.0, qq - Z * math.sqrt(max(qq * (1 - qq), 1e-9) / PARAMS.n_eff_margen))
                ev_ = evm.evaluate(qq, [(ask, 1e7)], bid, PARAMS.stake_usd, fee, q_low=q_bajo, side=lado)
                nivel, _ = evm.classify(ev_, 1e6, horas, est.ambiguedad, evm.SegmentStats())
                if not nivel.startswith("candidata"):
                    continue
                guardia = None
                if abs(qq - mid) > 0.30 or abs(_logit(qq) - _logit(mid)) > 2.5:
                    guardia = "discrepancia"
                elif lejos:
                    guardia = "mediana"
                elif not calibrada:
                    guardia = "sin_calibrar"
                gana = (i == idx) == (lado == "YES")
                acc = ev_.fill.shares
                costo = acc * (ev_.fill.avg_price + ev_.fee_per_share)
                fila["entradas"].append({
                    "label": labels[i], "lado": lado, "q": round(qq, 4), "mid": round(mid, 4), "ask": ask,
                    "ev": round(ev_.ev_net, 4), "guardia": guardia, "gana": gana,
                    "pnl": round(acc * (1.0 if gana else 0.0) - costo, 4),
                    "pnl_medio": round(PARAMS.stake_usd / mid * (1.0 if gana else 0.0) - PARAMS.stake_usd, 4)})
        filas.append(fila)
    return filas


# ============================================================================== estrategia en producción


HORA_CORTE = {c: (hh if dd == 0 else None) for c, dd, hh in CORTES}


def entradas_estrategia(filas: list[dict], est, spreads: list, fee: evm.FeeModel) -> tuple[list[dict], list[dict]]:
    """Aplica las reglas de producción (estrategia.py) a las filas: (entradas, eventos-corte evaluados)."""
    from .estrategia import coherente, decide, mezclar
    ents, evaluadas = [], []
    for f in filas:
        if f.get("estado") != "ok" or f["tipo"] not in est.tipos or f.get("plazo") not in est.plazos:
            continue
        hh = HORA_CORTE.get(f["corte"])
        if hh is None or not est.hora_desde <= hh < est.hora_hasta or not coherente(f["mercado"], est):
            continue
        p, idx = f["mercado"], f["idx"]
        qb = mezclar(f["q"], p, est.peso_modelo)
        m = np.clip(np.asarray(p, dtype=float), EPS, 1.0)
        m = m / m.sum()
        evaluadas.append({"fecha": f["fecha"], "corte": f["corte"], "log_mezcla": -math.log(max(float(qb[idx]), EPS)),
                          "log_mercado": -math.log(max(float(m[idx]), EPS)), "log_modelo": f["log_modelo"]})
        for i in range(len(p)):
            for lado in est.lados:
                qq = float(qb[i]) if lado == "YES" else 1.0 - float(qb[i])
                mid = float(p[i]) if lado == "YES" else 1.0 - float(p[i])
                if not 0.0 < mid < 1.0:
                    continue
                h = medio_spread(spreads, mid)
                ask = min(0.999, round(mid + h, 4))
                fps = fee.per_share(ask)
                entra, ev = decide(qq, mid, ask, fps, 2 * h, est)
                if not entra:
                    continue
                gana = (i == idx) == (lado == "YES")
                acc = PARAMS.stake_usd / ask
                ents.append({"fecha": f["fecha"], "corte": f["corte"], "icao": f["icao"], "i": i, "lado": lado, "precio": ask, "q": round(qq, 4), "ev": round(ev, 4), "gana": gana,
                             "pnl": round(acc * (1.0 if gana else 0.0) - acc * (ask + fps), 4)})
    return ents, evaluadas


def resumen_estrategia(filas: list[dict], est, spreads: list, fee: evm.FeeModel, inicio_prueba: str) -> dict:
    """Resultados de la estrategia de producción, separados en ajuste (antes) y prueba (después de inicio_prueba)."""
    ents, evals = entradas_estrategia(filas, est, spreads, fee)

    def bloque(es, ev):
        out = {"eventos": len(ev)}
        if ev:
            out.update({"log_mezcla": round(float(np.mean([e["log_mezcla"] for e in ev])), 4),
                        "log_mercado": round(float(np.mean([e["log_mercado"] for e in ev])), 4),
                        "log_modelo": round(float(np.mean([e["log_modelo"] for e in ev])), 4)})
            lo, hi = _bootstrap(_pares_por_dia(ev, lambda e: e["log_mezcla"] - e["log_mercado"]))
            out["dif_mezcla_mercado"] = round(out["log_mezcla"] - out["log_mercado"], 4)
            out["ic_dif"] = [lo, hi]
        if es:
            inv = PARAMS.stake_usd * len(es)
            lo, hi = _bootstrap(_pares_por_dia(es, lambda e: e["pnl"]), escala=PARAMS.stake_usd)
            out.update({"entradas": len(es), "aciertos": sum(e["gana"] for e in es), "invertido": round(inv, 2),
                        "pnl": round(sum(e["pnl"] for e in es), 2), "roi": round(sum(e["pnl"] for e in es) / inv, 4),
                        "ic_roi": [lo, hi], "dias": len({e["fecha"] for e in es})})
        else:
            out.update({"entradas": 0})
        return out

    aj = [e for e in ents if e["fecha"] < inicio_prueba]
    pr = [e for e in ents if e["fecha"] >= inicio_prueba]
    por_corte = {c: bloque([e for e in pr if e["corte"] == c], [v for v in evals if v["fecha"] >= inicio_prueba and v["corte"] == c])
                 for c in sorted({e["corte"] for e in evals})}
    acc, curva = 0.0, []
    for d in sorted({e["fecha"] for e in ents}):
        acc += sum(e["pnl"] for e in ents if e["fecha"] == d)
        curva.append([d, round(acc, 2)])
    return {"reglas": est.resumen(), "inicio_prueba": inicio_prueba,
            "ajuste": bloque(aj, [v for v in evals if v["fecha"] < inicio_prueba]),
            "prueba": bloque(pr, [v for v in evals if v["fecha"] >= inicio_prueba]),
            "prueba_por_corte": por_corte, "curva": curva,
            "por_lado": {l: bloque([e for e in pr if e["lado"] == l], []) for l in est.lados}}


# ============================================================================== resumen


def _bootstrap(pares: list[tuple[float, float]], escala: float = 1.0, n: int = 4000,
               semilla: int = 7) -> tuple[float | None, float | None]:
    """IC 95 % de sum(valores)/sum(cuentas)/escala remuestreando días completos.

    pares: (suma, cuenta) por día. Los eventos de un mismo día comparten el tiempo atmosférico, así que el
    remuestreo por día es más honesto que por evento.
    """
    if len(pares) < 5:
        return None, None
    S = np.asarray([a for a, _ in pares], dtype=float)
    C = np.asarray([b for _, b in pares], dtype=float)
    idx = np.random.default_rng(semilla).integers(0, len(pares), size=(n, len(pares)))
    v = S[idx].sum(axis=1) / (C[idx].sum(axis=1) * escala)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _pares_por_dia(filas: list[dict], valor) -> list[tuple[float, float]]:
    g = {}
    for f in filas:
        s = g.setdefault(f["fecha"], [0.0, 0])
        s[0] += valor(f)
        s[1] += 1
    return [tuple(v) for v in g.values()]


def resumir(filas: list[dict], meta: dict) -> dict:
    ok = [f for f in filas if f.get("estado") == "ok"]
    puntajes, operaciones, curva = [], [], {}

    def dif(fs):
        return float(np.mean([f["log_modelo"] - f["log_mercado"] for f in fs])) if fs else None

    def roi(es):
        inv = PARAMS.stake_usd * len(es)
        return sum(e["pnl"] for e in es) / inv if inv else None

    for corte in [c for c, _, _ in CORTES]:
        for tipo in ("max", "min", "todos"):
            fs = [f for f in ok if f["corte"] == corte and (tipo == "todos" or f["tipo"] == tipo)]
            if not fs:
                continue
            lo, hi = _bootstrap(_pares_por_dia(fs, lambda f: f["log_modelo"] - f["log_mercado"]))
            puntajes.append({
                "corte": corte, "tipo": tipo, "n": len(fs), "dias": len({f["fecha"] for f in fs}),
                "log_modelo": round(float(np.mean([f["log_modelo"] for f in fs])), 4),
                "log_mercado": round(float(np.mean([f["log_mercado"] for f in fs])), 4),
                "dif": round(dif(fs), 4), "ic": [lo, hi],
                "brier_modelo": round(float(np.mean([f["brier_modelo"] for f in fs])), 4),
                "brier_mercado": round(float(np.mean([f["brier_mercado"] for f in fs])), 4),
                "acierto_modelo": round(float(np.mean([f["acierto_modelo"] for f in fs])), 4),
                "acierto_mercado": round(float(np.mean([f["acierto_mercado"] for f in fs])), 4)})
            ents = [dict(e, fecha=f["fecha"], evento=f["evento"]) for f in fs for e in f["entradas"] if not e["guardia"]]
            if ents:
                lo, hi = _bootstrap(_pares_por_dia(ents, lambda e: e["pnl"]), escala=PARAMS.stake_usd)
                operaciones.append({
                    "corte": corte, "tipo": tipo, "n": len(ents), "eventos": len({e["evento"] for e in ents}),
                    "aciertos": sum(e["gana"] for e in ents), "invertido": round(PARAMS.stake_usd * len(ents), 2),
                    "pnl": round(sum(e["pnl"] for e in ents), 2), "roi": round(roi(ents), 4), "ic_roi": [lo, hi],
                    "pnl_medio": round(sum(e["pnl_medio"] for e in ents), 2),
                    "bloqueadas": sum(1 for f in fs for e in f["entradas"] if e["guardia"])})
            if tipo == "todos":
                acc, pts = 0.0, []
                for d in sorted({e["fecha"] for e in ents}):
                    acc += sum(e["pnl"] for e in ents if e["fecha"] == d)
                    pts.append([d, round(acc, 2)])
                curva[corte] = pts
    # por estación (ambos cortes)
    est = {}
    for f in ok:
        s = est.setdefault(f["icao"], {"icao": f["icao"], "ciudad": f["ciudad"], "n": 0, "dif": [], "pnl": 0.0, "ops": 0})
        s["n"] += 1
        s["dif"].append(f["log_modelo"] - f["log_mercado"])
        for e in f["entradas"]:
            if not e["guardia"]:
                s["ops"] += 1
                s["pnl"] += e["pnl"]
    estaciones = sorted(({**s, "dif": round(float(np.mean(s["dif"])), 3), "pnl": round(s["pnl"], 2)} for s in est.values()),
                        key=lambda s: s["dif"])
    con_met = [f for f in filas if f.get("metar") and f.get("ganador") and f["corte"] == CORTES[0][0]]
    acuerdo = {}
    for f in con_met:
        a = acuerdo.setdefault(f["fuente"], {"n": 0, "coinciden": 0})
        a["n"] += 1
        a["coinciden"] += f["metar"] == f["ganador"]
    cuenta, por_tipo = {}, {}
    for f in filas:
        cuenta[f["estado"]] = cuenta.get(f["estado"], 0) + 1
        t = por_tipo.setdefault(f"{f['corte']}_{f['tipo']}", {})
        t[f["estado"]] = t.get(f["estado"], 0) + 1
    return {**meta, "generado": iso(datetime.now(timezone.utc)), "version_modelo": MODEL_VERSION,
            "cobertura": {"filas": len(filas), **cuenta, "eventos": len({f["evento"] for f in filas}),
                          "eventos_evaluados": len({f["evento"] for f in ok}), "estaciones": len(est), "por_tipo": por_tipo},
            "acuerdo_metar_oficial": acuerdo, "puntajes": puntajes, "operaciones": operaciones, "curva": curva,
            "estaciones": estaciones, "veredicto": veredicto(puntajes, operaciones)}


def veredicto(puntajes: list[dict], operaciones: list[dict]) -> list[dict]:
    out = []
    for corte, nombre in (("vispera", "la víspera"), ("manana", "a las 9:00"), ("mediodia", "a mediodía"), ("tarde", "a las 15:00")):
        for tipo, tn in (("max", "máximas"), ("min", "mínimas")):
            s = next((x for x in puntajes if x["corte"] == corte and x["tipo"] == tipo), None)
            o = next((x for x in operaciones if x["corte"] == corte and x["tipo"] == tipo), None)
            if not s:
                continue
            lo, hi = s["ic"]
            if hi is not None and hi < 0:
                pron = "el modelo pronostica mejor que el mercado"
            elif lo is not None and lo > 0:
                pron = "el mercado pronostica mejor que el modelo"
            else:
                pron = "sin diferencia clara entre modelo y mercado"
            if o:
                a, b = o["ic_roi"]
                if a is not None and a > 0:
                    din = "las entradas simuladas ganan dinero"
                elif b is not None and b < 0:
                    din = "las entradas simuladas pierden dinero"
                else:
                    din = "las entradas simuladas no dan un resultado claro"
            else:
                din = "no hubo entradas simuladas"
            out.append({"corte": corte, "tipo": tipo, "texto": f"{tn.capitalize()}, {nombre}: {pron}; {din}."})
    return out


# ============================================================================== orquestación


def estaciones_para(http: Http, icaos: set[str]) -> dict[str, dict]:
    est = leer_json(DATA / "estado" / "estaciones.json", {}) or {}
    faltan = sorted(k for k in icaos if not (est.get(k) or {}).get("tz"))
    if faltan:
        nuevas = weather.estaciones_awc(http, faltan)
        tzs = weather.zonas_horarias(http, [(v["lat"], v["lon"]) for v in nuevas.values()]) if nuevas else []
        for (k, v), tz in zip(nuevas.items(), tzs):
            if tz:
                est[k] = {**v, "tz": tz}
    return {k: est[k] for k in icaos if (est.get(k) or {}).get("tz")}


def ejecutar(dias: int = 60, hasta: date | None = None, solo_simular: bool = False, presupuesto_min: float = 230.0,
             http: Http | None = None, hilos: int = 6, tipos: tuple = ("max",)) -> dict:
    t_ini = time.monotonic()
    queda = lambda: presupuesto_min * 60 - (time.monotonic() - t_ini)  # noqa: E731
    http_precios = http  # en pruebas se inyecta; en producción cada hilo usa su propio cliente
    http = http or Http(timeout=60, retries=3)
    hoy = datetime.now(timezone.utc).date()
    hasta = hasta or hoy - timedelta(days=2)
    desde = hasta - timedelta(days=dias - 1)
    log = lambda *a: print(f"[{(time.monotonic() - t_ini) / 60:5.1f} min]", *a, flush=True)  # noqa: E731
    # 1) eventos resueltos
    eventos = []
    d = desde
    while d <= hasta:
        try:
            eventos += eventos_del_dia(http, d, hoy) if not solo_simular else (_leer(CACHE / "eventos" / f"{d}.json") or [])
        except HttpError as e:
            log(f"eventos {d}: {e}")
        d += timedelta(days=1)
    eventos = [e for e in eventos if e["ganador"] in e["labels"] and e["tipo"] in tipos]
    log(f"{len(eventos)} eventos resueltos entre {desde} y {hasta}")
    estaciones = estaciones_para(http, {e["icao"] for e in eventos}) if not solo_simular else \
        {k: v for k, v in (leer_json(DATA / "estado" / "estaciones.json", {}) or {}).items() if v.get("tz")}
    eventos = [e for e in eventos if e["icao"] in estaciones]
    # 2) precios (en paralelo) y datos meteorológicos por estación (en otro hilo, IEM va despacio)
    precios: dict[str, dict] = {}
    datos: dict[str, dict] = {}
    errores: list[str] = []
    cal_desde = desde - timedelta(days=PARAMS.calib_dias + 2)

    def meteo():
        for k in sorted(estaciones):
            if queda() < 20 * 60:
                errores.append(f"sin tiempo para {k}")
                continue
            st = estaciones[k]
            es_eeuu = k.startswith("K") and st.get("pais") in ("US", "", None)
            try:
                datos[k] = datos_estacion(http, k, st, cal_desde, hasta + timedelta(days=1), hoy, es_eeuu)
                errores.extend(datos[k].pop("errores"))
            except Exception as e:  # noqa: BLE001
                errores.append(f"datos {k}: {type(e).__name__}: {e}")
            log(f"datos {k}: {len(datos.get(k, {}).get('metar', []))} METAR")

    def precio(ev):
        if queda() < 15 * 60:
            return ev["id"], None
        st = estaciones[ev["icao"]]
        try:
            return ev["id"], precios_evento(ev, cortes_utc(date.fromisoformat(ev["fecha"]), st["tz"]), http_precios)
        except Exception as e:  # noqa: BLE001
            errores.append(f"precios {ev['id']}: {type(e).__name__}: {e}")
            return ev["id"], None

    if solo_simular:
        for ev in eventos:
            precios[ev["id"]] = _leer(CACHE / "precios10" / f"{ev['id']}.json")
        for k, st in estaciones.items():
            datos[k] = {"prev": {"t": [], "d1": {}, "d2": {}}, "metar": [], "nbs": []}
            for a, _ in _tramos(cal_desde, hasta + timedelta(days=1)):
                for clave in ("prev", "metar", "nbs"):
                    v = _leer(CACHE / CARPETA[clave] / k / f"{a.isoformat()}.json")
                    if v is None:
                        continue
                    if clave == "prev":
                        P, n0, n1 = datos[k]["prev"], len(datos[k]["prev"]["t"]), len(v["t"])
                        P["t"] += v["t"]
                        for kk in ("d1", "d2"):
                            for m in set(P[kk]) | set(v[kk]):
                                P[kk].setdefault(m, [None] * n0)
                                P[kk][m] += v[kk].get(m) or [None] * n1
                    else:
                        datos[k][clave] += v
    else:
        with cf.ThreadPoolExecutor(max_workers=hilos + 1) as ex:
            fut_meteo = ex.submit(meteo)
            hechos = 0
            for eid, pr in ex.map(precio, eventos):
                precios[eid] = pr
                hechos += 1
                if hechos % 200 == 0:
                    log(f"precios: {hechos}/{len(eventos)}")
            fut_meteo.result()
    log(f"precios de {sum(v is not None for v in precios.values())} eventos; datos de {len(datos)} estaciones")
    # 3) simulación
    spreads = tabla_spreads()
    fee = evm.FeeModel(PARAMS.fee_rate)
    filas = []
    por_est = {}
    for ev in eventos:
        por_est.setdefault(ev["icao"], []).append(ev)
    for k, evs in sorted(por_est.items()):
        if k not in datos or not datos[k]["prev"]["t"] or not datos[k]["metar"]:
            filas += [{"evento": e["id"], "icao": k, "ciudad": e["ciudad"], "fecha": e["fecha"], "tipo": e["tipo"],
                       "corte": c, "fuente": tipo_fuente(e["fuente"]), "ganador": e["ganador"], "metar": None,
                       "estado": "sin_datos_meteo"} for e in evs for c, _, _ in CORTES]
            continue
        est = Estacion(k, estaciones[k], datos[k])
        for ev in sorted(evs, key=lambda e: e["fecha"]):
            try:
                filas += simular_evento(est, ev, precios.get(ev["id"]), spreads, fee)
            except Exception as e:  # noqa: BLE001
                errores.append(f"simulación {ev['id']}: {type(e).__name__}: {e}")
    meta = {"ventana": {"desde": desde.isoformat(), "hasta": hasta.isoformat(), "dias": dias}, "tipos": list(tipos),
            "cortes": {c: f"{'día anterior' if dd else 'mismo día'} {hh}:00 hora local" for c, dd, hh in CORTES},
            "spreads": spreads, "comision": PARAMS.fee_rate, "stake": PARAMS.stake_usd,
            "fuentes": {t: sum(1 for e in eventos if tipo_fuente(e["fuente"]) == t) for t in ("aviationweather", "weather.gov", "wunderground", "otra")},
            "errores": errores[:50], "n_errores": len(errores), "duracion_min": round((time.monotonic() - t_ini) / 60, 1)}
    resumen = resumir(filas, meta)
    from .estrategia import ESTRATEGIA
    inicio_prueba = (hasta - timedelta(days=max(7, dias // 3) - 1)).isoformat()
    resumen["estrategia"] = resumen_estrategia(filas, ESTRATEGIA, spreads, fee, inicio_prueba)
    SALIDA.mkdir(parents=True, exist_ok=True)
    escribir_json(SALIDA / "resumen.json", resumen, indent=1)
    with gzip.open(SALIDA / "eventos.jsonl.gz", "wt", encoding="utf-8") as f:
        for x in filas:
            f.write(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n")
    log(f"listo: {resumen['cobertura']}")
    return resumen
