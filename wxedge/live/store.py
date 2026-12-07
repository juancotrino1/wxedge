"""Persistencia en archivos de texto dentro del repositorio (JSON y JSONL).

Se versiona con git en cada ciclo, así que se prefieren archivos pequeños, particionados por
fecha y de solo agregar.
"""
from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from ..metar import MetarObs, parse_metar
from .config import DATA


def _default(o):
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))


def _limpia(o):
    """NaN/inf no son JSON válido: se guardan como null."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _limpia(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_limpia(v) for v in o]
    return o


def leer_json(path: Path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def escribir_json(path: Path, obj, indent: int | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_limpia(obj), f, ensure_ascii=False, separators=(",", ":") if indent is None else None,
                  indent=indent, default=_default)
    os.replace(tmp, path)


def agregar_jsonl(path: Path, filas: list[dict]):
    if not filas:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in filas:
            f.write(json.dumps(_limpia(r), ensure_ascii=False, separators=(",", ":"), default=_default) + "\n")


def leer_jsonl(path: Path) -> list[dict]:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    try:
                        out.append(json.loads(ln))
                    except json.JSONDecodeError:
                        continue
    except FileNotFoundError:
        pass
    return out


class MetarStore:
    """METAR crudos por fecha UTC de observación: data/metar/AAAA-MM-DD.txt (ICAO\\tISO\\tMETAR)."""

    def __init__(self, base: Path | None = None):
        self.base = (base or DATA) / "metar"

    def _path(self, d: date) -> Path:
        return self.base / f"{d.isoformat()}.txt"

    def cargar(self, desde: date, hasta: date) -> dict[str, list[MetarObs]]:
        out: dict[str, list[MetarObs]] = {}
        d = desde
        while d <= hasta:
            p = self._path(d)
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    for ln in f:
                        parts = ln.rstrip("\n").split("\t")
                        if len(parts) != 3:
                            continue
                        icao, iso, raw = parts
                        ref = datetime.fromisoformat(iso)
                        o = parse_metar(raw, ref)
                        if o is not None:
                            out.setdefault(icao, []).append(o)
            d += timedelta(days=1)
        return out

    def agregar(self, obs: list[MetarObs]) -> int:
        """Guarda los informes nuevos (sin duplicar). Devuelve cuántos se agregaron."""
        por_dia: dict[date, list[MetarObs]] = {}
        for o in obs:
            por_dia.setdefault(o.obs_time_utc.date(), []).append(o)
        nuevos = 0
        for d, lst in por_dia.items():
            p = self._path(d)
            existentes = set()
            if p.exists():
                with open(p, encoding="utf-8") as f:
                    existentes = {ln.rstrip("\n") for ln in f}
            filas = []
            for o in sorted(lst, key=lambda x: (x.station, x.obs_time_utc, x.raw)):
                ln = f"{o.station}\t{o.obs_time_utc.isoformat()}\t{o.raw}"
                if ln not in existentes:
                    existentes.add(ln)
                    filas.append(ln)
            if filas:
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "a", encoding="utf-8") as f:
                    f.write("\n".join(filas) + "\n")
                nuevos += len(filas)
        return nuevos

    def ultimo(self, obs_por_icao: dict[str, list[MetarObs]], icao: str) -> datetime | None:
        lst = obs_por_icao.get(icao) or []
        return max((o.obs_time_utc for o in lst), default=None)
