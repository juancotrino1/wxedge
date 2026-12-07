"""Lectura de METAR y reconstrucción del valor de resolución diario.

Implementa la regla vigente (dic-2026) de los mercados de temperatura de Polymarket:
  * cuentan los METAR rutinarios (también los que no llevan etiqueta) y los corregidos (COR);
  * los SPECI no cuentan;
  * valor = grupo T (décimas de °C) o, si falta, la temperatura entera del cuerpo;
  * el día se define en la hora local de la estación, con horario de verano;
  * si hay varias versiones para la misma hora de observación, cuenta la última publicada.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Iterable
from zoneinfo import ZoneInfo

from .contracts import qualifying_value

_TIME = re.compile(r"\b(\d{2})(\d{2})(\d{2})Z\b")
_BODY_TEMP = re.compile(r"(?<![A-Z0-9/])(M?\d{2})/(M?\d{2})?(?=\s|$)")
_TGROUP = re.compile(r"\bT([01])(\d{3})(?:([01])(\d{3}))?\b")
_STATION = re.compile(r"\b([A-Z][A-Z0-9]{3})\b")


@dataclass(frozen=True)
class MetarObs:
    station: str
    obs_time_utc: datetime
    report_type: str  # 'METAR' o 'SPECI'
    corrected: bool
    temp_tenths_c: int | None  # grupo T
    temp_whole_c: int | None  # cuerpo
    raw: str

    @property
    def value_tenths(self) -> int | None:
        """Valor que califica en décimas de °C (grupo T o cuerpo × 10)."""
        if self.temp_tenths_c is not None:
            return self.temp_tenths_c
        if self.temp_whole_c is not None:
            return self.temp_whole_c * 10
        return None


def _parse_signed(token: str) -> int:
    return -int(token[1:]) if token.startswith("M") else int(token)


def parse_metar(raw: str, ref: datetime) -> MetarObs | None:
    """Analiza un METAR crudo. `ref` (UTC) fija el año y el mes del grupo DDHHMMZ."""
    text = " ".join(raw.strip().split())
    if not text:
        return None
    report_type = "SPECI" if text.startswith("SPECI") else "METAR"
    corrected = bool(re.search(r"\bCOR\b", text.partition(" RMK ")[0]))
    body = re.sub(r"^(METAR|SPECI)\s+", "", text)
    body = re.sub(r"^COR\s+", "", body)
    m_station = _STATION.match(body)
    m_time = _TIME.search(body)
    if not m_station or not m_time:
        return None
    day, hh, mm = (int(g) for g in m_time.groups())
    obs = _resolve_day(ref, day, hh, mm)
    main, _, remarks = body.partition(" RMK ")
    m_body = _BODY_TEMP.search(main)
    whole = _parse_signed(m_body.group(1)) if m_body else None
    m_t = _TGROUP.search(remarks) if remarks else None
    tenths = None
    if m_t:
        tenths = int(m_t.group(2)) * (-1 if m_t.group(1) == "1" else 1)
    return MetarObs(
        station=m_station.group(1),
        obs_time_utc=obs,
        report_type=report_type,
        corrected=corrected,
        temp_tenths_c=tenths,
        temp_whole_c=whole,
        raw=text,
    )


def _resolve_day(ref: datetime, day: int, hh: int, mm: int) -> datetime:
    """Elige el mes correcto para un DDHHMMZ cercano a `ref` (cambios de mes)."""
    ref = ref.astimezone(timezone.utc)
    candidates = []
    for delta_month in (-1, 0, 1):
        y, mth = ref.year, ref.month + delta_month
        if mth == 0:
            y, mth = y - 1, 12
        elif mth == 13:
            y, mth = y + 1, 1
        try:
            candidates.append(datetime(y, mth, day, hh, mm, tzinfo=timezone.utc))
        except ValueError:
            continue
    return min(candidates, key=lambda d: abs(d - ref))


@dataclass(frozen=True)
class DailyValue:
    station: str
    local_date: date
    max_tenths_c: int | None
    value: int | None  # valor entero en la unidad del mercado
    unit: str
    n_routine: int
    tgroup_share: float
    hour_of_max_local: int | None


def daily_qualifying_value(
    observations: Iterable[MetarObs], tz: str, local_date: date, unit: str
) -> DailyValue:
    zone = ZoneInfo(tz)
    latest: dict[datetime, MetarObs] = {}
    station = ""
    for o in observations:
        station = station or o.station
        if o.report_type == "SPECI":
            continue
        if o.obs_time_utc.astimezone(zone).date() != local_date:
            continue
        if o.value_tenths is None:
            continue
        latest[o.obs_time_utc] = o  # la última versión publicada para esa hora reemplaza a la anterior
    obs = list(latest.values())
    if not obs:
        return DailyValue(station, local_date, None, None, unit, 0, 0.0, None)
    best = max(obs, key=lambda o: o.value_tenths)
    share = sum(o.temp_tenths_c is not None for o in obs) / len(obs)
    return DailyValue(
        station=station,
        local_date=local_date,
        max_tenths_c=best.value_tenths,
        value=int(qualifying_value(best.value_tenths, unit)),
        unit=unit,
        n_routine=len(obs),
        tgroup_share=share,
        hour_of_max_local=best.obs_time_utc.astimezone(zone).hour,
    )


def utc_window_for_local_day(tz: str, local_date: date) -> tuple[datetime, datetime]:
    """Intervalo UTC [inicio, fin) que cubre el día local (útil para pedir datos)."""
    zone = ZoneInfo(tz)
    start = datetime(local_date.year, local_date.month, local_date.day, tzinfo=zone)
    end = start + timedelta(days=1)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)
