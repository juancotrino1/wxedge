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
import io
import math
import re
from datetime import date, datetime, timedelta, timezone

import numpy as np

from ..metar import MetarObs, parse_metar
from .config import AWC, IEM_ASOS, OM_ENSEMBLE, OM_FORECAST, OM_PREVIOUS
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


def metar_iem(http: Http, icao: str, desde: date, hasta: date, ref: datetime) -> list[MetarObs]:
    """METAR rutinarios históricos (report_type=3) desde IEM."""
    http.pace("iem", 6.0)
    txt = http.get(IEM_ASOS, params=[
        ("station", iem_id(icao)), ("data", "metar"),
        ("year1", desde.year), ("month1", desde.month), ("day1", desde.day),
        ("year2", hasta.year), ("month2", hasta.month), ("day2", hasta.day),
        ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"),
        ("trace", "T"), ("direct", "no"), ("report_type", "3")], expect="text", timeout=60)
    obs = []
    for row in csv.DictReader(io.StringIO(txt)):
        raw = (row.get("metar") or "").strip()
        valid = row.get("valid") or ""
        if not raw or raw == "M":
            continue
        try:
            vt = datetime.strptime(valid, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            vt = ref
        o = parse_metar(raw, vt)
        if o is not None:
            obs.append(o)
    return obs
