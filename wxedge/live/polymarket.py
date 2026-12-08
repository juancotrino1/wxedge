"""Polymarket (solo lectura): descubrimiento de eventos de temperatura, libros y resolución oficial.

Estructura verificada el 7-dic-2026 con el evento 1515851
('Highest temperature in NYC on December 8?'):
  * etiquetas: 84 weather, 103040 daily-temperature, 104596 highest-temperature, ciudad...
  * resolutionSource: https://aviationweather.gov/api/data/metar?ids=KLGA&format=raw&date=...&hours=30
    (eventos antiguos traen una URL de Wunderground con el código al final de la ruta)
  * endDate = 12:00 UTC del día medido; el mercado sigue abierto hasta resolverse
  * 11 mercados por evento; groupItemTitle '39°F or below', '40-41°F', ..., '58°F or higher'
  * outcomes, outcomePrices y clobTokenIds llegan como texto con un arreglo JSON
CLOB: GET /book?token_id= y POST /books con [{"token_id": ...}]; precios y tamaños como texto.
Nunca se colocan órdenes: este módulo no tiene ninguna función de escritura.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

from ..contracts import Bracket, parse_bracket, validate_partition
from .config import CLOB, GAMMA, ICAO_RESPALDO, MESES, TAG_DAILY_TEMPERATURE
from .http import Http, HttpError


def _lista(v) -> list:
    if v is None:
        return []
    if isinstance(v, list):
        return v
    try:
        out = json.loads(v)
        return out if isinstance(out, list) else []
    except (TypeError, ValueError):
        return []


def _f(v):
    try:
        return None if v is None or v == "" else float(v)
    except (TypeError, ValueError):
        return None


def _ts(s) -> datetime | None:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


@dataclass
class Mercado:
    id: str
    label: str
    bracket: Bracket
    token_yes: str | None
    token_no: str | None
    precio_yes: float | None      # outcomePrices (precio mostrado por Polymarket)
    tick: float | None
    min_size: float | None
    closed: bool
    accepting: bool | None


@dataclass
class Evento:
    id: str
    slug: str
    titulo: str
    tipo: str                     # 'max' o 'min'
    icao: str | None
    ciudad: str
    fecha: date                   # día local que se mide
    unidad: str                   # 'F' o 'C'
    mercados: list[Mercado]
    end_date: datetime | None
    closed: bool
    volumen: float
    liquidez: float
    fuente: str
    descripcion: str = ""
    avisos: list[str] = field(default_factory=list)

    @property
    def brackets(self) -> list[Bracket]:
        return [m.bracket for m in self.mercados]


_RX_TITULO = re.compile(r"^(Highest|Lowest) temperature in (.+?) on ([A-Za-z]+) (\d{1,2})\??$", re.I)
_RX_SLUG_FECHA = re.compile(r"-on-([a-z]+)-(\d{1,2})-(\d{4})$")
_RX_IDS = re.compile(r"[?&]ids=([A-Z0-9]{4})", re.I)
_RX_RUTA = re.compile(r"/([A-Z]{4})(?:[/?#.]|$)")
_RX_PAREN = re.compile(r"\(([A-Z]{4})\)")


def icao_de(fuente: str, descripcion: str, ciudad: str) -> str | None:
    for rx, txt in ((_RX_IDS, fuente), (_RX_RUTA, fuente), (_RX_PAREN, descripcion),
                    (_RX_IDS, descripcion), (_RX_RUTA, descripcion)):
        m = rx.search(txt or "")
        if m:
            return m.group(1).upper()
    return ICAO_RESPALDO.get(ciudad.strip().lower())


def fecha_de(slug: str, titulo: str, end_date: datetime | None) -> date | None:
    m = _RX_SLUG_FECHA.search(slug or "")
    if m and m.group(1) in MESES:
        try:
            return date(int(m.group(3)), MESES[m.group(1)], int(m.group(2)))
        except ValueError:
            pass
    m = _RX_TITULO.match((titulo or "").strip())
    if m and end_date and m.group(3).lower() in MESES:
        mes, dia = MESES[m.group(3).lower()], int(m.group(4))
        for y in (end_date.year, end_date.year - 1, end_date.year + 1):
            try:
                d = date(y, mes, dia)
            except ValueError:
                continue
            if abs((d - end_date.date()).days) <= 3:
                return d
    return end_date.date() if end_date else None


def parse_evento(ev: dict) -> Evento | None:
    titulo = (ev.get("title") or "").strip()
    m = _RX_TITULO.match(titulo)
    if not m:
        return None
    tipo = "max" if m.group(1).lower() == "highest" else "min"
    ciudad = m.group(2).strip()
    end = _ts(ev.get("endDate"))
    fecha = fecha_de(ev.get("slug", ""), titulo, end)
    fuente = ev.get("resolutionSource") or ""
    desc = ev.get("description") or ""
    mercados, avisos = [], []
    for mk in ev.get("markets") or []:
        label = (mk.get("groupItemTitle") or "").strip()
        try:
            br = parse_bracket(label)
        except ValueError:
            avisos.append(f"intervalo no reconocido: {label!r}")
            continue
        outs = [str(o).strip().lower() for o in _lista(mk.get("outcomes"))]
        toks = [str(t) for t in _lista(mk.get("clobTokenIds"))]
        precios = _lista(mk.get("outcomePrices"))
        iy = outs.index("yes") if "yes" in outs else 0
        ino = outs.index("no") if "no" in outs else 1
        mercados.append(Mercado(
            id=str(mk.get("id")), label=label, bracket=br,
            token_yes=toks[iy] if len(toks) > iy else None,
            token_no=toks[ino] if len(toks) > ino else None,
            precio_yes=_f(precios[iy]) if len(precios) > iy else None,
            tick=_f(mk.get("orderPriceMinTickSize")), min_size=_f(mk.get("orderMinSize")),
            closed=bool(mk.get("closed")), accepting=mk.get("acceptingOrders"),
        ))
    if not mercados:
        return None
    mercados.sort(key=lambda x: x.bracket.lo if x.bracket.lo is not None else -10**9)
    unidades = {x.bracket.unit for x in mercados}
    if len(unidades) != 1:
        return None
    try:
        validate_partition([x.bracket for x in mercados])
    except ValueError as e:
        avisos.append(f"intervalos incompletos: {e}")
    return Evento(
        id=str(ev.get("id")), slug=ev.get("slug", ""), titulo=titulo, tipo=tipo,
        icao=icao_de(fuente, desc, ciudad), ciudad=ciudad, fecha=fecha, unidad=unidades.pop(),
        mercados=mercados, end_date=end, closed=bool(ev.get("closed")),
        volumen=_f(ev.get("volume")) or 0.0, liquidez=_f(ev.get("liquidity")) or 0.0,
        fuente=fuente, descripcion=desc[:2000], avisos=avisos,
    )


def listar_eventos(http: Http, ahora: datetime, dias_atras: int = 4, dias_adelante: int = 5,
                   max_paginas: int = 12) -> tuple[list[Evento], list[str]]:
    """Eventos de temperatura diaria no cerrados con endDate en la ventana indicada."""
    avisos, vistos, out = [], set(), []
    params = {
        "tag_id": TAG_DAILY_TEMPERATURE, "closed": "false", "limit": 100,
        "end_date_min": (ahora - timedelta(days=dias_atras)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_date_max": (ahora + timedelta(days=dias_adelante)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "order": "endDate", "ascending": "true",
    }
    for page in range(max_paginas):
        lote = http.get(f"{GAMMA}/events", params={**params, "offset": page * 100})
        if isinstance(lote, dict):
            lote = lote.get("data") or lote.get("events") or []
        for raw in lote:
            if str(raw.get("id")) in vistos:
                continue
            vistos.add(str(raw.get("id")))
            e = parse_evento(raw)
            if e is None:
                continue
            if e.end_date and not (ahora - timedelta(days=dias_atras) <= e.end_date
                                   <= ahora + timedelta(days=dias_adelante)):
                continue
            out.append(e)
        if len(lote) < 100:
            break
    else:
        avisos.append("se alcanzó el máximo de páginas de eventos")
    return out, avisos


def eventos_por_id(http: Http, ids: list[str]) -> dict[str, dict]:
    """Consulta eventos concretos (para saber si ya se resolvieron)."""
    out = {}
    for i in range(0, len(ids), 20):
        chunk = ids[i:i + 20]
        lote = http.get(f"{GAMMA}/events", params=[("id", x) for x in chunk] + [("limit", 100)])
        if isinstance(lote, dict):
            lote = lote.get("data") or []
        for ev in lote:
            out[str(ev.get("id"))] = ev
    return out


def _iso_pm(s) -> str | None:
    """'2026-12-08 16:35:14.304492+00' o '2026-12-08T16:35:14Z' → '2026-12-08T16:35:14Z'."""
    if not s:
        return None
    try:
        t = str(s).strip().replace(" ", "T")
        if t.endswith("+00"):
            t += ":00"
        d = datetime.fromisoformat(t.replace("Z", "+00:00"))
        return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None


def resultado_oficial(ev_raw: dict) -> dict | None:
    """Intervalo ganador según Polymarket, si el evento ya se resolvió.

    Exige todos los mercados cerrados y precios de liquidación (1 para el ganador, 0 para el resto): un mercado
    cerrado pero aún sin resolver conserva su último precio (p. ej. 0,995) y no cuenta.
    """
    ganadores, cerrados, total, dudosos, auto, cierre = [], 0, 0, 0, False, None
    for mk in ev_raw.get("markets") or []:
        total += 1
        outs = [str(o).strip().lower() for o in _lista(mk.get("outcomes"))]
        precios = [_f(p) for p in _lista(mk.get("outcomePrices"))]
        iy = outs.index("yes") if "yes" in outs else 0
        if not mk.get("closed"):
            continue
        cerrados += 1
        auto = auto or bool(mk.get("automaticallyResolved"))
        ct = _iso_pm(mk.get("closedTime"))
        if ct and (cierre is None or ct > cierre):
            cierre = ct
        p = precios[iy] if len(precios) > iy else None
        if p is None:
            dudosos += 1
        elif p >= 0.9999:
            ganadores.append((mk.get("groupItemTitle") or "").strip())
        elif p > 0.0001:
            dudosos += 1
    if total and cerrados == total and len(ganadores) == 1 and not dudosos:
        return {"label": ganadores[0], "fuente": "polymarket", "automatico": auto,
                "cerrado": cierre or _iso_pm(ev_raw.get("closedTime"))}
    return None


# ------------------------------------------------------------------------------ libros


@dataclass
class Libro:
    token: str
    bids: list[tuple[float, float]]   # mayor a menor
    asks: list[tuple[float, float]]   # menor a mayor
    last: float | None
    tick: float | None
    ts: str | None

    @property
    def best_bid(self):
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self):
        return self.asks[0][0] if self.asks else None

    @property
    def mid(self):
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2

    def mostrado(self):
        """Precio que muestra Polymarket: punto medio, o último precio si el spread > 0,10."""
        if self.mid is None:
            return self.last
        if self.best_ask - self.best_bid > 0.10 and self.last is not None:
            return self.last
        return self.mid


def parse_libro(d: dict) -> Libro:
    def lv(xs):
        out = []
        for x in xs or []:
            p, s = _f(x.get("price")), _f(x.get("size"))
            if p is not None and s is not None and s > 0:
                out.append((p, s))
        return out

    return Libro(
        token=str(d.get("asset_id") or d.get("token_id") or ""),
        bids=sorted(lv(d.get("bids")), reverse=True), asks=sorted(lv(d.get("asks"))),
        last=_f(d.get("last_trade_price")), tick=_f(d.get("tick_size")), ts=d.get("timestamp"),
    )


def libros(http: Http, tokens: list[str], lote: int = 40) -> tuple[dict[str, Libro], list[str]]:
    """Libros de órdenes en lote (POST /books); si falla, uno por uno (GET /book)."""
    out, avisos = {}, []
    tokens = [t for t in dict.fromkeys(tokens) if t]
    pendientes = []
    for i in range(0, len(tokens), lote):
        chunk = tokens[i:i + lote]
        try:
            res = http.post(f"{CLOB}/books", json=[{"token_id": t} for t in chunk], retries=2)
            for d in res or []:
                lb = parse_libro(d)
                if lb.token:
                    out[lb.token] = lb
            pendientes += [t for t in chunk if t not in out]
        except HttpError as e:
            avisos.append(f"/books falló ({e}); se piden uno por uno")
            pendientes += chunk

    def uno(t):
        try:
            return t, parse_libro(http.get(f"{CLOB}/book", params={"token_id": t}, retries=1))
        except HttpError:
            return t, None

    if pendientes:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for t, lb in ex.map(uno, pendientes):
                if lb is not None:
                    lb.token = lb.token or t
                    out[t] = lb
    return out, avisos[:3]
