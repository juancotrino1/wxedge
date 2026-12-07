"""Valor de resolución a partir de METAR: máxima o mínima del día local, con control de calidad."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from ..contracts import qualifying_value
from ..metar import MetarObs


def rutinarios_del_dia(obs: list[MetarObs], tz: str, dia: date, hasta: datetime | None = None) -> list[MetarObs]:
    """METAR rutinarios del día local (sin SPECI); si hay varias versiones de una hora, gana COR."""
    zona = ZoneInfo(tz)
    por_hora: dict[datetime, MetarObs] = {}
    for o in obs:
        if o.report_type == "SPECI" or o.value_tenths is None:
            continue
        if o.obs_time_utc.astimezone(zona).date() != dia:
            continue
        if hasta is not None and o.obs_time_utc > hasta:
            continue
        prev = por_hora.get(o.obs_time_utc)
        if prev is None or (o.corrected and not prev.corrected):
            por_hora[o.obs_time_utc] = o
    return sorted(por_hora.values(), key=lambda o: o.obs_time_utc)


def extremo_del_dia(obs: list[MetarObs], tz: str, dia: date, unidad: str, tipo: str,
                    hasta: datetime | None = None) -> dict:
    """Máxima (tipo='max') o mínima ('min') en décimas de °C y su valor entero en la unidad."""
    rut = rutinarios_del_dia(obs, tz, dia, hasta)
    zona = ZoneInfo(tz)
    if not rut:
        return {"n": 0, "valor": None, "decimas": None, "completo": False, "brecha_max_h": None,
                "fraccion_grupo_t": 0.0, "hora_local": None}
    elegido = max(rut, key=lambda o: o.value_tenths) if tipo == "max" else min(rut, key=lambda o: o.value_tenths)
    inicio = datetime(dia.year, dia.month, dia.day, tzinfo=zona)
    fin = inicio + timedelta(days=1)
    marcas = [inicio] + [o.obs_time_utc.astimezone(zona) for o in rut] + [fin]
    brecha = max((b - a).total_seconds() / 3600 for a, b in zip(marcas, marcas[1:]))
    return {
        "n": len(rut),
        "decimas": int(elegido.value_tenths),
        "valor": int(qualifying_value(int(elegido.value_tenths), unidad)),
        "completo": brecha <= 2.05,
        "brecha_max_h": round(brecha, 2),
        "fraccion_grupo_t": round(sum(o.temp_tenths_c is not None for o in rut) / len(rut), 3),
        "hora_local": elegido.obs_time_utc.astimezone(zona).strftime("%H:%M"),
    }
