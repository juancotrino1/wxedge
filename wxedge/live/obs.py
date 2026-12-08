"""Valor de resolución a partir de METAR: máxima o mínima del día local, con control de calidad."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from ..contracts import qualifying_value
from ..metar import MetarObs


def _rutinarios(obs: list[MetarObs], desde: datetime, hasta: datetime) -> list[MetarObs]:
    por_hora: dict[datetime, MetarObs] = {}
    for o in obs:
        if o.report_type == "SPECI" or o.value_tenths is None or not (desde <= o.obs_time_utc <= hasta):
            continue
        prev = por_hora.get(o.obs_time_utc)
        if prev is None or (o.corrected and not prev.corrected):
            por_hora[o.obs_time_utc] = o
    return sorted(por_hora.values(), key=lambda o: o.obs_time_utc)


def picos(serie: list[MetarObs]) -> set[datetime]:
    """Datos sospechosos: un salto de más de 5 °C que se deshace en el informe siguiente (o >8 °C en el último).

    Ejemplo real: KORD 6-dic-2026 09:51, T02000089 (20,0 °C) entre dos informes de 10,0 °C.
    """
    malos = set()
    for i, o in enumerate(serie):
        prev = serie[i - 1] if i > 0 else None
        nxt = serie[i + 1] if i + 1 < len(serie) else None
        if prev is None or (o.obs_time_utc - prev.obs_time_utc).total_seconds() > 2.5 * 3600:
            continue
        d1 = (o.value_tenths - prev.value_tenths) / 10.0
        if nxt is not None and (nxt.obs_time_utc - o.obs_time_utc).total_seconds() <= 2.5 * 3600:
            d2 = (o.value_tenths - nxt.value_tenths) / 10.0
            if abs(d1) > 5 and abs(d2) > 5 and d1 * d2 > 0:
                malos.add(o.obs_time_utc)
        elif abs(d1) > 8:
            malos.add(o.obs_time_utc)
    return malos


def rutinarios_del_dia(obs: list[MetarObs], tz: str, dia: date, hasta: datetime | None = None,
                       con_picos: bool = False) -> list[MetarObs]:
    """METAR rutinarios del día local (sin SPECI); si hay varias versiones de una hora, gana COR.

    Descarta los picos sospechosos salvo con_picos=True (la regla oficial no los descarta: se informan aparte).
    """
    zona = ZoneInfo(tz)
    inicio = datetime(dia.year, dia.month, dia.day, tzinfo=zona)
    fin = inicio + timedelta(days=1)
    tope = min(fin, hasta) if hasta is not None else fin
    # se miran 3 h antes y después para poder juzgar los extremos del día
    serie = _rutinarios(obs, inicio - timedelta(hours=3), (hasta or fin + timedelta(hours=3)))
    malos = set() if con_picos else picos(serie)
    return [o for o in serie if inicio <= o.obs_time_utc < tope and o.obs_time_utc not in malos]


def extremo_del_dia(obs: list[MetarObs], tz: str, dia: date, unidad: str, tipo: str,
                    hasta: datetime | None = None) -> dict:
    """Máxima (tipo='max') o mínima ('min') en décimas de °C y su valor entero en la unidad."""
    rut = rutinarios_del_dia(obs, tz, dia, hasta)
    todos = rutinarios_del_dia(obs, tz, dia, hasta, con_picos=True)
    zona = ZoneInfo(tz)
    descartados = [{"hora": o.obs_time_utc.astimezone(zona).strftime("%H:%M"), "decimas": int(o.value_tenths)}
                   for o in todos if o.obs_time_utc not in {x.obs_time_utc for x in rut}]
    if not rut:
        return {"n": 0, "valor": None, "decimas": None, "completo": False, "brecha_max_h": None,
                "fraccion_grupo_t": 0.0, "hora_local": None, "descartados": descartados}
    elegido = max(rut, key=lambda o: o.value_tenths) if tipo == "max" else min(rut, key=lambda o: o.value_tenths)
    inicio = datetime(dia.year, dia.month, dia.day, tzinfo=zona)
    fin = inicio + timedelta(days=1)
    marcas = [inicio] + [o.obs_time_utc.astimezone(zona) for o in rut] + [fin]
    brecha = max((b - a).total_seconds() / 3600 for a, b in zip(marcas, marcas[1:]))
    out = {
        "n": len(rut),
        "decimas": int(elegido.value_tenths),
        "valor": int(qualifying_value(int(elegido.value_tenths), unidad)),
        "completo": brecha <= 2.05,
        "brecha_max_h": round(brecha, 2),
        "fraccion_grupo_t": round(sum(o.temp_tenths_c is not None for o in rut) / len(rut), 3),
        "hora_local": elegido.obs_time_utc.astimezone(zona).strftime("%H:%M"),
        "descartados": descartados,
    }
    if descartados:
        # valor que daría la regla oficial si nadie corrige el dato sospechoso
        sin_filtro = max(todos, key=lambda o: o.value_tenths) if tipo == "max" else min(todos, key=lambda o: o.value_tenths)
        out["valor_con_picos"] = int(qualifying_value(int(sin_filtro.value_tenths), unidad))
    return out


def extremo_confirmado(obs: list[MetarObs], tz: str, dia: date, unidad: str, tipo: str,
                       hasta: datetime) -> dict | None:
    """Máxima (o mínima) observada hasta `hasta` que el resto del día ya no puede deshacer.

    La máxima del día solo puede subir y la mínima solo bajar, así que este valor ya decide algunos intervalos
    antes de que termine el día. Por prudencia: si el extremo lo marca el último informe y saltó más de 3 °C
    respecto al anterior, se espera al siguiente; y si ese día hubo un dato sospechoso, no se decide nada antes
    del resultado oficial.
    """
    rut = rutinarios_del_dia(obs, tz, dia, hasta)
    if len(rutinarios_del_dia(obs, tz, dia, hasta, con_picos=True)) != len(rut):
        return None
    if len(rut) >= 2 and abs(rut[-1].value_tenths - rut[-2].value_tenths) > 30:
        rut = rut[:-1]
    if not rut:
        return None
    el = max(rut, key=lambda o: o.value_tenths) if tipo == "max" else min(rut, key=lambda o: o.value_tenths)
    return {"valor": int(qualifying_value(int(el.value_tenths), unidad)), "decimas": int(el.value_tenths),
            "hora_local": el.obs_time_utc.astimezone(ZoneInfo(tz)).strftime("%H:%M"), "n": len(rut)}


def decide_si(label: str, tipo: str, valor: int) -> bool | None:
    """¿Ya se sabe si gana el SÍ de este intervalo, con un extremo confirmado `valor`? True/False, o None."""
    from ..contracts import parse_bracket
    try:
        b = parse_bracket(label)
    except ValueError:
        return None
    if tipo == "max":  # la máxima final será ≥ valor
        if b.hi is not None and valor > b.hi:
            return False
        if b.hi is None and b.lo is not None and valor >= b.lo:
            return True
    else:  # la mínima final será ≤ valor
        if b.lo is not None and valor < b.lo:
            return False
        if b.lo is None and b.hi is not None and valor <= b.hi:
            return True
    return None
