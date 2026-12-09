"""Observaciones (AWC, IEM) y pronósticos (Open-Meteo) para las estaciones de los eventos.

Formatos verificados el 7-dic-2026:
  * AWC /metar?format=raw devuelve una línea por informe ('METAR ...' o 'SPECI ...'), del más
    reciente al más antiguo, con un tope de 400 líneas por consulta.
  * AWC /stationinfo?format=json: id, icaoId, lat, lon, elev, site, country...
  * Open-Meteo ensemble: claves temperature_2m_<modelo> (control) y
    temperature_2m_memberNN_<modelo>, con sufijos ecmwf_ifs025_ensemble, ncep_gefs025,
    icon_seamless_eps, gem_global_ensemble, ecmwf_aifs025_ensemble.
  * Previous runs: temperature_2m_previous_day1_<modelo>.
  * IEM asos.py (data=metar, report_type=3): CSV station,valid,metar sin prefijo METAR/SPECI;
    limita la frecuencia por IP (HTTP 429).
"""
from __future__ import annotations

import csv
from dataclasses import replace
from collections import Counter
import io
import math
import re
from datetime import date, datetime, timedelta, timezone

import numpy as np

from ..metar import MetarObs, parse_metar
from .config import AWC, IEM_ASOS, IEM_MOS, OM_ENSEMBLE, OM_FORECAST, OM_PREVIOUS
from .http import Http

# ------------------------------------------------------------------------------ METAR (AWC)


def metar_awc(http: Http, icaos: list[str], horas: int, ahora: datetime) -> tuple[list[MetarObs], list[str]]:
    """METAR recientes; agrupa estaciones para no pasar el tope de 400 líneas."""
    obs, avisos = [], []
    por_consulta = max(1, min(20, 300 // max(1, horas * 3)))
    for i in range(0, len(icaos), por_consulta):
        chunk = icaos[i:i + por_consulta]
        txt = http.get(f"{AWC}/metar", params={"ids": ",".join(chunk), "format": "raw", "hours": horas},
                       expect="text")
        lineas = [x.strip() for x in txt.splitlines() if x.strip()]
        if len(lineas) >= 400:
            avisos.append(f"AWC devolvió 400 líneas para {','.join(chunk)} (posible recorte)")
        for ln in lineas:
            o = parse_metar(ln, ahora)
            if o is not None:
                obs.append(o)
    return obs, avisos


def estaciones_awc(http: Http, icaos: list[str]) -> dict[str, dict]:
    out = {}
    for i in range(0, len(icaos), 20):
        res = http.get(f"{AWC}/stationinfo", params={"ids": ",".join(icaos[i:i + 20]), "format": "json"})
        for s in res or []:
            k = (s.get("icaoId") or s.get("id") or "").upper()
            if k and s.get("lat") is not None and s.get("lon") is not None:
                out[k] = {"lat": float(s["lat"]), "lon": float(s["lon"]), "elev": s.get("elev"),
                          "nombre": s.get("site") or k, "pais": s.get("country") or ""}
    return out


def zonas_horarias(http: Http, coords: list[tuple[float, float]]) -> list[str | None]:
    """Zona horaria IANA de cada coordenada (Open-Meteo, timezone=auto)."""
    out = []
    for i in range(0, len(coords), 20):
        chunk = coords[i:i + 20]
        res = http.get(OM_FORECAST, params={
            "latitude": ",".join(f"{a:.4f}" for a, _ in chunk),
            "longitude": ",".join(f"{b:.4f}" for _, b in chunk),
            "hourly": "temperature_2m", "timezone": "auto", "forecast_days": 1})
        res = res if isinstance(res, list) else [res]
        out += [r.get("timezone") for r in res]
    return out


# ------------------------------------------------------------------------------ ensemble

_RX_MIEMBRO = re.compile(r"^temperature_2m(?:_member(\d+))?_(.+)$")


def ensemble(http: Http, lat: float, lon: float, modelos: tuple) -> dict:
    """Pronóstico por conjuntos horario en UTC. Devuelve {'t': [epoch], 'modelos': {m: [[...]]}}."""
    res = http.get(OM_ENSEMBLE, params={
        "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "hourly": "temperature_2m",
        "models": ",".join(modelos), "timezone": "GMT", "past_days": 1, "forecast_days": 4})
    return parse_ensemble(res)


def parse_ensemble(res: dict) -> dict:
    h = res.get("hourly") or {}
    tiempos = [int(datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp()) for t in h.get("time", [])]
    modelos: dict[str, dict[int, list]] = {}
    for k, v in h.items():
        m = _RX_MIEMBRO.match(k)
        if not m or k == "time":
            continue
        miembro = int(m.group(1)) if m.group(1) else 0
        modelos.setdefault(m.group(2), {})[miembro] = [None if x is None else round(float(x), 2) for x in v]
    out = {}
    for mod, miembros in modelos.items():
        filas = [miembros[k] for k in sorted(miembros)]
        # descarta miembros sin ningún dato
        filas = [f for f in filas if any(x is not None for x in f)]
        if filas:
            out[mod] = filas
    return {"t": tiempos, "modelos": out, "elev": res.get("elevation")}


def extremos_diarios(ens: dict, inicio_utc: datetime, fin_utc: datetime, tipo: str,
                     desde_utc: datetime | None = None, min_horas: int = 18) -> dict[str, np.ndarray]:
    """Máxima (o mínima) de cada miembro en [inicio, fin) — o desde `desde_utc` si se indica."""
    t = np.asarray(ens["t"], dtype=np.int64)
    a = int((desde_utc or inicio_utc).timestamp())
    b = int(fin_utc.timestamp())
    sel = (t >= a) & (t < b)
    n_sel = int(sel.sum())
    out = {}
    if n_sel == 0 or (desde_utc is None and n_sel < min_horas):
        return out
    need = min_horas if desde_utc is None else 1
    for mod, filas in ens["modelos"].items():
        x = np.asarray([[np.nan if v is None else v for v in f] for f in filas], dtype=float)
        if x.ndim != 2 or x.shape[1] != t.size:
            continue
        x = x[:, sel]
        ok = np.isfinite(x).sum(axis=1) >= need
        if not ok.any():
            continue
        with np.errstate(all="ignore"):
            v = np.nanmax(x[ok], axis=1) if tipo == "max" else np.nanmin(x[ok], axis=1)
        v = v[np.isfinite(v)]
        if v.size:
            out[mod] = v
    return out


# ------------------------------------------------------------------------------ calibración


def previous_runs(http: Http, lat: float, lon: float, modelos: tuple, dias: int) -> dict:
    res = http.get(OM_PREVIOUS, params={
        "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
        "hourly": "temperature_2m_previous_day1,temperature_2m_previous_day2",
        "models": ",".join(modelos), "timezone": "GMT", "past_days": dias, "forecast_days": 1})
    h = res.get("hourly") or {}
    tiempos = [int(datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp()) for t in h.get("time", [])]
    out = {"t": tiempos, "d1": {}, "d2": {}}
    for k, v in h.items():
        m = re.match(r"^temperature_2m_previous_day([12])_(.+)$", k)
        if m:
            out[f"d{m.group(1)}"][m.group(2)] = [np.nan if x is None else float(x) for x in v]
    return out


def iem_id(icao: str) -> str:
    """IEM usa el identificador de 3 letras para las estaciones de EE. UU. contiguo (KLGA -> LGA)."""
    return icao[1:] if len(icao) == 4 and icao.startswith("K") else icao


def marcar_especiales(obs: list[MetarObs]) -> list[MetarObs]:
    """Marca SPECI los informes fuera del horario fijo de la estación.

    IEM separa «rutinarios» (tipo 3) de «especiales» (tipo 4) con un solo minuto de corte por hora, así que
    en las estaciones que informan cada 30 minutos (casi todas fuera de EE. UU.) la mitad de sus METAR
    quedan como especiales. Aquí se decide por el horario propio de la estación: son rutinarios los informes
    en los minutos que se repiten en al menos el 25 % de las horas (±1 minuto); los demás se tratan como SPECI,
    igual que el sistema hace con los datos de AWC.
    """
    if not obs:
        return obs
    horas = {o.obs_time_utc.replace(minute=0, second=0, microsecond=0) for o in obs}
    cuenta = Counter(o.obs_time_utc.minute for o in obs if o.report_type != "SPECI")
    fijos = {m for m, c in cuenta.items() if c >= 0.25 * len(horas)}
    validos = {(m + d) % 60 for m in fijos for d in (-1, 0, 1)}
    return [o if o.report_type == "SPECI" or o.obs_time_utc.minute in validos else replace(o, report_type="SPECI") for o in obs]


def metar_iem_filas(http: Http, icao: str, desde: date, hasta: date, timeout: float = 120) -> list[list[str]]:
    """[valid, crudo] de IEM con informes rutinarios y especiales (tipos 3 y 4)."""
    http.pace("iem", 6.0)
    txt = http.get(IEM_ASOS, params=[
        ("station", iem_id(icao)), ("data", "metar"),
        ("year1", desde.year), ("month1", desde.month), ("day1", desde.day),
        ("year2", hasta.year), ("month2", hasta.month), ("day2", hasta.day),
        ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"),
        ("trace", "T"), ("direct", "no"), ("report_type", "3"), ("report_type", "4")], expect="text", timeout=timeout)
    filas, vistos = [], set()
    for row in csv.DictReader(io.StringIO(txt)):
        raw = (row.get("metar") or "").strip()
        valid = row.get("valid") or ""
        if raw and raw != "M" and valid and (valid, raw) not in vistos:
            vistos.add((valid, raw))
            filas.append([valid, raw])
    return filas


def obs_de_filas(filas: list[list[str]]) -> list[MetarObs]:
    obs = []
    for valid, raw in filas:
        try:
            vt = datetime.strptime(valid, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        o = parse_metar(raw, vt)
        if o is not None:
            obs.append(o)
    obs.sort(key=lambda o: o.obs_time_utc)
    return marcar_especiales(obs)


def metar_iem(http: Http, icao: str, desde: date, hasta: date, ref: datetime) -> list[MetarObs]:
    """METAR históricos desde IEM; los que no siguen el horario fijo de la estación quedan como SPECI."""
    return obs_de_filas(metar_iem_filas(http, icao, desde, hasta, timeout=90))


# ------------------------------------------------------------------------------ v1: deterministas y NBS


def deterministas(http: Http, lat: float, lon: float, modelos: tuple) -> dict:
    """Pronósticos deterministas horarios (UTC) de varios modelos. {'t': [epoch], 'modelos': {m: [...]}}."""
    res = http.get(OM_FORECAST, params={
        "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "hourly": "temperature_2m",
        "models": ",".join(modelos), "timezone": "GMT", "past_days": 1, "forecast_days": 4})
    return parse_deterministas(res, modelos)


def parse_deterministas(res: dict, modelos: tuple) -> dict:
    h = res.get("hourly") or {}
    tiempos = [int(datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp()) for t in h.get("time", [])]
    out = {}
    for k, v in h.items():
        if k == "time" or not k.startswith("temperature_2m"):
            continue
        m = k[len("temperature_2m_"):] if k != "temperature_2m" else (modelos[0] if len(modelos) == 1 else "")
        vals = [None if x is None else round(float(x), 2) for x in v]
        if m and sum(x is not None for x in vals) >= 24:
            out[m] = vals
    return {"t": tiempos, "modelos": out}


def extremo_det(det: dict, modelo: str, inicio_utc: datetime, fin_utc: datetime, tipo: str,
                desde_utc: datetime | None = None, min_horas: int = 20) -> float | None:
    t = np.asarray(det["t"], dtype=np.int64)
    serie = det["modelos"].get(modelo)
    if serie is None or len(serie) != t.size:
        return None
    a = int((desde_utc or inicio_utc).timestamp())
    sel = (t >= a) & (t < int(fin_utc.timestamp()))
    x = np.asarray([np.nan if v is None else v for v in serie], dtype=float)[sel]
    if np.isfinite(x).sum() < (min_horas if desde_utc is None else 1):
        return None
    return float(np.nanmax(x) if tipo == "max" else np.nanmin(x))


def valor_det(det: dict, modelo: str, ts: datetime) -> float | None:
    t = np.asarray(det["t"], dtype=np.int64)
    serie = det["modelos"].get(modelo)
    if serie is None or not t.size:
        return None
    i = int(np.argmin(np.abs(t - ts.timestamp())))
    if abs(t[i] - ts.timestamp()) > 5400 or serie[i] is None:
        return None
    return float(serie[i])


def nbs_iem(http: Http, icao: str, desde: datetime, hasta: datetime) -> list[dict]:
    """NBM de estación (NBS) desde el archivo MOS de IEM: máxima/mínima (txn) y su desviación (xnd), en °F."""
    http.pace("iem", 6.0)
    txt = http.get(IEM_MOS, params=[("station", icao), ("model", "NBS"),
                                    ("sts", desde.strftime("%Y-%m-%dT%H:%MZ")), ("ets", hasta.strftime("%Y-%m-%dT%H:%MZ")),
                                    ("format", "csv")], expect="text", timeout=60)
    out = []
    for row in csv.DictReader(io.StringIO(txt)):
        txn = row.get("txn")
        if not txn:
            continue
        try:
            out.append({"runtime": datetime.strptime(row["runtime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc),
                        "ftime": datetime.strptime(row["ftime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc),
                        "txn": float(txn), "xnd": float(row["xnd"]) if row.get("xnd") else None})
        except (KeyError, ValueError):
            continue
    return out


def nbs_para(filas: list[dict], dia: date, tipo: str, emitido_antes: datetime | None = None) -> tuple[float, float | None] | None:
    """Pronóstico NBS (°C) de la máxima (ftime día+1 00Z) o la mínima (ftime día 12Z), el más reciente disponible."""
    ft = datetime(dia.year, dia.month, dia.day, tzinfo=timezone.utc) + (timedelta(days=1) if tipo == "max" else timedelta(hours=12))
    cand = [f for f in filas if f["ftime"] == ft and (emitido_antes is None or f["runtime"] <= emitido_antes)]
    if not cand:
        return None
    f = max(cand, key=lambda x: x["runtime"])
    return (f["txn"] - 32) * 5 / 9, (None if f["xnd"] is None else f["xnd"] * 5 / 9)
