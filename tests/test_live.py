"""Prueba de extremo a extremo del ciclo con respuestas que imitan el formato real de cada servicio."""
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="wxedge_test_"))
os.environ["WXEDGE_ROOT"] = str(TMP)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from wxedge.live import pipeline, polymarket  # noqa: E402
from wxedge.live.pipeline import iso  # noqa: E402
from wxedge.live.http import HttpError  # noqa: E402

LABELS = ["39°F or below", "40-41°F", "42-43°F", "44-45°F", "46-47°F", "48-49°F", "50-51°F", "52-53°F",
          "54-55°F", "56-57°F", "58°F or higher"]


def evento_gamma(eid, dia, precios, cerrado=False, ganador=None):
    mercados = []
    for i, lab in enumerate(LABELS):
        p = precios[i]
        op = ["1", "0"] if (cerrado and lab == ganador) else (["0", "1"] if cerrado else [str(p), str(round(1 - p, 4))])
        mercados.append({
            "id": str(7600000 + eid * 20 + i), "question": f"Will the highest temperature in NYC be {lab}?",
            "groupItemTitle": lab, "outcomes": json.dumps(["Yes", "No"]), "outcomePrices": json.dumps(op),
            "clobTokenIds": json.dumps([f"tokY{eid}_{i}", f"tokN{eid}_{i}"]), "closed": cerrado,
            "acceptingOrders": not cerrado, "orderPriceMinTickSize": 0.01, "orderMinSize": 5,
            "endDate": f"{dia.isoformat()}T12:00:00Z",
        })
    mes = dia.strftime("%B").lower()
    return {
        "id": str(eid), "title": f"Highest temperature in NYC on {dia.strftime('%B')} {dia.day}?",
        "slug": f"highest-temperature-in-nyc-on-{mes}-{dia.day}-{dia.year}",
        "endDate": f"{dia.isoformat()}T12:00:00Z", "closed": cerrado, "volume": "152000.5", "liquidity": "30000",
        "resolutionSource": f"https://aviationweather.gov/api/data/metar?ids=KLGA&format=raw&date={(dia + timedelta(days=1)).isoformat()}T08:00:00Z&hours=30",
        "description": "This market will resolve to the highest temperature reported at LaGuardia Airport (KLGA)...",
        "markets": mercados,
    }


def metar_linea(t: datetime, temp_dec: int, speci=False):
    tg = f"T{0 if temp_dec >= 0 else 1}{abs(temp_dec):03d}0011"
    tw = round(temp_dec / 10)
    cuerpo = f"{'M' if tw < 0 else ''}{abs(tw):02d}/01"
    tipo = "SPECI" if speci else "METAR"
    return f"{tipo} KLGA {t.strftime('%d%H%M')}Z 29010KT 10SM FEW060 {cuerpo} A2981 RMK AO2 SLP093 {tg}"


def temp_klga(t: datetime) -> float:
    """Curva diaria sintética (°C): mínimo ~5 °C a las 11Z, máximo ~10.6 °C a las 19Z."""
    h = (t.hour + t.minute / 60)
    return 7.8 + 2.8 * math.sin((h - 13) / 24 * 2 * math.pi)


class FakeHttp:
    def __init__(self, ahora, eventos, resolver=None):
        self.ahora = ahora
        self.eventos = eventos
        self.resolver = resolver or {}
        self.stats = {}
        self.llamadas = []

    def pace(self, *a, **k):
        pass

    def resumen(self):
        return {"fake": {"ok": len(self.llamadas)}}

    def get(self, url, params=None, expect="json", **kw):
        self.llamadas.append(url)
        p = dict(params) if isinstance(params, dict) else {}
        if "gamma-api" in url:
            if isinstance(params, list):  # por id
                ids = [v for k, v in params if k == "id"]
                return [self.resolver.get(i) for i in ids if i in self.resolver]
            return self.eventos if p.get("offset", 0) == 0 else []
        if url.endswith("/metar"):
            horas = int(p["hours"])
            lineas = []
            t = self.ahora.replace(minute=51, second=0, microsecond=0)
            if t > self.ahora:
                t -= timedelta(hours=1)
            while t > self.ahora - timedelta(hours=horas):
                lineas.append(metar_linea(t, int(round(temp_klga(t) * 10))))
                t -= timedelta(hours=1)
            lineas.insert(3, metar_linea(self.ahora - timedelta(hours=2, minutes=10), 250, speci=True))  # SPECI absurdo: no debe contar
            return "\n".join(lineas)
        if url.endswith("/stationinfo"):
            return [{"icaoId": "KLGA", "lat": 40.77945, "lon": -73.88027, "elev": 9, "site": "New York/La Guardia Arpt", "country": "US"}]
        if "ensemble-api" in url:
            base = self.ahora.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
            tiempos = [base + timedelta(hours=i) for i in range(24 * 5)]
            rng = np.random.default_rng(1)
            hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in tiempos]}
            for suf, n, sesgo in (("ecmwf_ifs025_ensemble", 51, -0.6), ("ncep_gefs025", 31, -0.2), ("icon_seamless_eps", 40, -0.9)):
                for k in range(n):
                    ruido = rng.normal(0, 0.8)
                    serie = [round(temp_klga(t) + sesgo + ruido + rng.normal(0, 0.2), 1) for t in tiempos]
                    key = f"temperature_2m_{suf}" if k == 0 else f"temperature_2m_member{k:02d}_{suf}"
                    hourly[key] = serie
            return {"latitude": 40.75, "longitude": -73.75, "elevation": 1, "hourly": hourly}
        if "previous-runs" in url:
            dias = int(p["past_days"])
            base = self.ahora.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=dias)
            tiempos = [base + timedelta(hours=i) for i in range(24 * (dias + 1))]
            hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in tiempos]}
            rng = np.random.default_rng(3)
            for j, m in enumerate(p["models"].split(",")):
                for d in (1, 2):
                    hourly[f"temperature_2m_previous_day{d}_{m}"] = [round(temp_klga(t) - 0.7 + 0.15 * ((j % 3) - 1) + rng.normal(0, 0.3 + 0.05 * j), 1) for t in tiempos]
            return {"hourly": hourly}
        if "mos.py" in url:
            q = dict(params)
            desde = datetime.strptime(q["sts"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
            hasta = datetime.strptime(q["ets"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
            filas = ["runtime,ftime,model,txn,xnd,station"]
            rt = desde.replace(hour=0, minute=0)
            while rt <= hasta:
                for dd in range(0, 3):
                    dia = (rt + timedelta(days=dd)).date()
                    ft_max = datetime(dia.year, dia.month, dia.day, tzinfo=timezone.utc) + timedelta(days=1)
                    mx = max(temp_klga(datetime(dia.year, dia.month, dia.day, h, tzinfo=timezone.utc)) for h in range(24))
                    filas.append(f"{rt:%Y-%m-%d %H:%M:%S},{ft_max:%Y-%m-%d %H:%M:%S},NBS,{round(mx * 9 / 5 + 32)},1.0,KLGA")
                rt += timedelta(hours=12)
            return "\n".join(filas)
        if url.startswith("https://api.open-meteo.com") and p.get("timezone") == "auto":
            return {"timezone": "America/New_York", "utc_offset_seconds": -18000}
        if url.startswith("https://api.open-meteo.com"):
            base = self.ahora.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
            tiempos = [base + timedelta(hours=i) for i in range(24 * 5)]
            hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in tiempos]}
            for j, m in enumerate(p["models"].split(",")):
                hourly[f"temperature_2m_{m}"] = [round(temp_klga(t) - 0.7 + 0.15 * ((j % 3) - 1), 1) for t in tiempos]
            return {"hourly": hourly}
        if "mesonet" in url:
            q = dict(params)
            desde = datetime(int(q["year1"]), int(q["month1"]), int(q["day1"]), tzinfo=timezone.utc)
            hasta = datetime(int(q["year2"]), int(q["month2"]), int(q["day2"]), tzinfo=timezone.utc)
            filas = ["station,valid,metar"]
            t = desde.replace(minute=51)
            while t < hasta:
                raw = metar_linea(t, int(round(temp_klga(t) * 10)))[6:]
                filas.append(f"LGA,{t.strftime('%Y-%m-%d %H:%M')},{raw}")
                t += timedelta(hours=1)
            return "\n".join(filas)
        raise HttpError(f"sin simulación para {url}")

    def post(self, url, json=None, **kw):
        self.llamadas.append(url)
        out = []
        for item in json:
            tok = item["token_id"]
            i = int(tok.split("_")[1])
            centro = {5: 0.30, 6: 0.55, 7: 0.12}.get(i, 0.01)
            bid, ask = max(0.001, round(centro - 0.01, 3)), min(0.999, round(centro + 0.01, 3))
            out.append({"asset_id": tok, "bids": [{"price": str(round(bid - 0.01 * k, 3)), "size": "300"} for k in range(3)],
                        "asks": [{"price": str(round(ask + 0.01 * k, 3)), "size": "300"} for k in range(3)],
                        "last_trade_price": str(centro), "tick_size": "0.01", "timestamp": "1"})
        return out


def test_ciclo_completo():
    ahora = datetime(2026, 12, 7, 23, 0, tzinfo=timezone.utc)  # 18:00 en Nueva York
    hoy, manana = ahora.date(), ahora.date() + timedelta(days=1)
    precios = [0.001, 0.001, 0.002, 0.003, 0.01, 0.30, 0.55, 0.12, 0.01, 0.002, 0.001]
    eventos = [evento_gamma(1001, hoy, precios), evento_gamma(1002, manana, precios)]
    http = FakeHttp(ahora, eventos)
    c = pipeline.Ciclo(ahora=ahora, http=http)
    salud = c.ejecutar()
    malas = {k: v for k, v in salud["etapas"].items() if not v["ok"]}
    assert not malas, malas
    assert salud["etapas"]["eventos"]["con_estacion"] == 2
    assert set(c.predicciones) == {"1001", "1002"}
    # hoy: ya pasó la máxima (≈10.6 °C ≈ 51 °F a las 14 h local); queda casi toda la masa ahí
    p_hoy = c.predicciones["1001"]["pred"]
    assert abs(p_hoy.probs.sum() - 1) < 1e-9
    obs_max_dec = max(int(round(temp_klga(t) * 10)) for t in [datetime(2026, 12, 7, h, 51, tzinfo=timezone.utc) for h in range(5, 23)])
    from wxedge.contracts import qualifying_value
    valor = int(qualifying_value(obs_max_dec, "F"))
    idx = [i for i, l in enumerate(LABELS) if (l.startswith(str(valor)) or l.startswith(str(valor - 1) + "-"))][0]
    assert p_hoy.probs[idx] > 0.9, (valor, p_hoy.probs)
    assert p_hoy.observado == valor
    # el SPECI de 25 °C no cuenta
    assert p_hoy.observado < 60
    # mañana: distribución razonable alrededor de ~51 °F, con calibración que corrige -0.7 °C
    p_man = c.predicciones["1002"]["pred"]
    assert 47 < p_man.p50 < 55, p_man.p50
    assert p_man.plazo == 1
    assert c.calib["KLGA"]["max"]["n"] >= 30
    assert abs(c.calib["KLGA"]["max"]["sesgo"] - 0.7) < 0.5
    # v1: calibración por modelo (incluye NBS en EE. UU.) y predicción con la mezcla
    v1 = c.calib["KLGA"]["v1"]["max"]
    assert "NBS" in v1["modelos"] and len(v1["modelos"]) >= 5 and v1["blend"]["rmse1"] > 0
    assert c.predicciones["1002"]["version"] == "v1-mezcla"
    assert c.predicciones["1002"]["snap"]["version"] == "v1-mezcla"
    # señales y tablero
    data = json.loads((TMP / "site" / "data.json").read_text())
    assert len(data["eventos"]) == 2 and data["eventos"][0]["brackets"]
    assert data["salud"]["etapas"]["tablero"]["ok"] if "tablero" in data["salud"]["etapas"] else True
    reg = json.loads((TMP / "data" / "estado" / "eventos.json").read_text())
    assert reg["1002"]["pred_vispera"]["q"]

    # segundo ciclo: 9-dic, el 8 ya terminó; hay METAR completos y resolución oficial
    ahora2 = datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc)
    dia8 = manana
    # valor METAR del 8: máxima de la curva sintética
    maxdec = max(int(round(temp_klga(datetime(2026, 12, 8, h, 51, tzinfo=timezone.utc)) * 10)) for h in range(0, 24))
    v8 = int(qualifying_value(maxdec, "F"))
    ganador = [l for l in LABELS if l.startswith(f"{v8 - (v8 % 2)}-")][0]
    resolver = {"1002": evento_gamma(1002, dia8, precios, cerrado=True, ganador=ganador)}
    http2 = FakeHttp(ahora2, [], resolver)
    # METAR de todo el día 8 (local) guardados por un ciclo de relleno
    from wxedge.live.store import MetarStore
    from wxedge.metar import parse_metar
    lineas = []
    t = datetime(2026, 12, 8, 4, 51, tzinfo=timezone.utc)
    while t < datetime(2026, 12, 9, 6, 0, tzinfo=timezone.utc):
        lineas.append(parse_metar(metar_linea(t, int(round(temp_klga(t) * 10))), t))
        t += timedelta(hours=1)
    MetarStore().agregar(lineas)
    c2 = pipeline.Ciclo(ahora=ahora2, http=http2)
    s2 = c2.ejecutar()
    assert all(v["ok"] for v in s2["etapas"].values()), s2["etapas"]
    r = c2.eventos_reg["1002"]
    assert r["resultado_oficial"]["label"] == ganador
    assert r["resultado_metar"]["label"] == ganador, (r["resultado_metar"], ganador)
    assert "pred_vispera" in r["puntaje"]
    ops = [t for t in c2.papel if t["evento"] == "1002"]
    for t in ops:
        assert t["estado"] == "cerrada"
        assert t["acerto"] == ((t["label"] == ganador) == (t["lado"] == "YES"))
    data2 = json.loads((TMP / "site" / "data.json").read_text())
    assert any(p["id"] == "1002" and p["oficial"] == ganador for p in data2["predicciones"])
    # tablero: entradas de "Ahora" registradas y serie de capital coherente
    assert "entradas" in data2["ahora"] and "vigilar" in data2["ahora"]
    for x in data2["ahora"]["entradas"]:
        assert x["registro"] in ("registrada", "sin_capital", "limite", "sin_liquidez")
        if x["precio_max"] is not None:
            assert 0 < x["precio_max"] < 1
    cap = data2["capital"]
    assert cap["inicial"] == 1000 and len(cap["serie"]) >= 2
    a = cap["actual"]
    liq = [t for t in c2.papel if t["estado"] in ("cerrada", "provisional")]
    abiertas = [t for t in c2.papel if t["estado"] == "abierta"]
    assert abs(a["caja"] - (1000 + sum(t["pnl"] for t in liq) - sum(t["costo_total"] for t in abiertas))) < 0.02
    assert abs(a["capital"] - (a["caja"] + a["valor_abierto"])) < 0.02
    # estrategia de órdenes límite: mismo esquema de capital, con lo reservado en ofertas pendientes
    ap = a["pasiva"]
    assert abs(ap["capital"] - (ap["caja"] + ap["valor_abierto"] + ap["reservado"])) < 0.02
    assert "ordenes" in data2["papel"]["pasiva"] and "cuenta" in data2["papel"]["pasiva"]
    assert all("realizado_p" in p for p in cap["serie"])


def test_parse_evento_real():
    e = polymarket.parse_evento(evento_gamma(5, datetime(2026, 12, 8).date(), [0.1] * 11))
    assert e.icao == "KLGA" and e.tipo == "max" and e.unidad == "F" and len(e.mercados) == 11
    assert e.fecha.isoformat() == "2026-12-08"
    assert e.mercados[0].bracket.lo is None and e.mercados[-1].bracket.hi is None
    raw = evento_gamma(6, datetime(2026, 12, 8).date(), [0.1] * 11)
    raw["title"] = "Lowest temperature in Munich on December 8?"
    raw["resolutionSource"] = "https://www.wunderground.com/history/daily/de/munich/EDDM"
    for m, lab in zip(raw["markets"], ["-11°C or below"] + [f"{x}°C" for x in range(-10, -1)] + ["-1°C or higher"]):
        m["groupItemTitle"] = lab
    e = polymarket.parse_evento(raw)
    assert e.tipo == "min" and e.icao == "EDDM" and e.unidad == "C"


def test_minimas_y_negdist():
    from wxedge.contracts import parse_bracket
    from wxedge.live import model
    brs = [parse_bracket(x) for x in ["-3°C or below", "-2°C", "-1°C", "0°C", "1°C", "2°C or higher"]]
    ahora = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
    ext = {"a": np.full(30, -0.4) + np.random.default_rng(0).normal(0, 0.5, 30)}
    p = model.predecir("min", brs, "Europe/Berlin", ahora.date() + timedelta(days=1), ahora, ext, None, None, None, "whole")
    assert abs(p.probs.sum() - 1) < 1e-9
    assert brs[int(np.argmax(p.probs))].label in ("0°C", "-1°C")
    # mismo día con mínima ya observada de -2.0 °C: valores por encima de -2 °C son imposibles
    p2 = model.predecir("min", brs, "Europe/Berlin", ahora.date(), ahora, ext, {"a": np.full(30, 3.0)}, -20, None, "whole")
    assert p2.probs[0] + p2.probs[1] > 0.99, p2.probs


def test_pico_kord_6_dic():
    """Dato real: KORD 6-dic-2026 09:51 local, T02000089 entre informes de 10,0 °C."""
    from wxedge.live import obs as obsm
    from wxedge.metar import parse_metar
    serie = [(0, 94), (1, 89), (2, 89), (3, 89), (4, 94), (5, 100), (6, 94), (7, 94), (8, 100), (9, 200), (10, 100), (11, 100),
             (12, 94), (13, 94), (14, 89), (15, 83), (16, 72), (17, 67), (18, 61), (19, 56), (20, 56), (21, 50), (22, 44), (23, 22)]
    lst = []
    for h, dec in serie:
        t = datetime(2026, 12, 6, 6, 51, tzinfo=timezone.utc) + timedelta(hours=h)  # 00:51 CST = 06:51 UTC
        raw = f"METAR KORD {t:%d%H%M}Z 27010KT 10SM CLR {round(dec / 10):02d}/01 A3000 RMK AO2 T0{dec:03d}0011"
        lst.append(parse_metar(raw, t))
    ex = obsm.extremo_del_dia(lst, "America/Chicago", datetime(2026, 12, 6).date(), "F", "max")
    assert ex["decimas"] == 100 and ex["valor"] == 50
    assert ex["descartados"] == [{"hora": "09:51", "decimas": 200}]
    assert ex["valor_con_picos"] == 68


def test_ordenes_limite():
    """Oferta al bid + 1 tick; se llena solo si el ask baja a ese precio; se cancela con las salvaguardas; vence."""
    from types import SimpleNamespace
    from wxedge.live.polymarket import Libro
    t0 = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    c = pipeline.Ciclo(ahora=t0, http=FakeHttp(t0, []))
    c.ordenes, c.papel_pasivo = [], []
    c.eventos_reg = {"E1": {"mercados": [{"id": "M1", "yes": "tokY"}, {"id": "M2", "yes": "tokY2"}]}}
    e = SimpleNamespace(id="E1", ciudad="NYC", icao="KLGA", fecha=t0.date(), tipo="max", unidad="F", titulo="t",
                        mercados=[SimpleNamespace(id="M1"), SimpleNamespace(id="M2")])
    fila = lambda m, lado, q, qb, guardia=None: {"mercado": m, "lado": lado, "label": "48-49°F", "q": q, "q_bajo": qb,
                                                "precio_max": round(qb - 0.01, 2), "plazo": 0, "guardia": guardia}
    f1, f2 = fila("M1", "YES", 0.60, 0.52), fila("M2", "NO", 0.80, 0.74)
    fin = t0 + timedelta(hours=10)
    c.predicciones = {"E1": {"fin": fin, "version": "v1-mezcla", "evento": e, "q_mezcla": [0.60, 0.20]}}
    c.libros = {"tokY": Libro("tokY", [(0.40, 100)], [(0.45, 100)], 0.42, 0.01, None),
                "tokY2": Libro("tokY2", [(0.20, 100)], [(0.30, 100)], 0.25, 0.01, None)}
    r = c._ordenes([(10.0, f1, e, None, None), (9.0, f2, e, None, None)])
    assert r["nuevas"] == 2
    o1, o2 = c.ordenes
    assert o1["precio"] == 0.41 and o1["lado"] == "YES"
    assert o2["precio"] == 0.71  # NO: bid = 1 - 0.30 = 0.70 → +1 tick; ask NO = 0.80
    assert abs(c.caja(pasiva=True) - (1000 - 0.41 * o1["acciones"] - 0.71 * o2["acciones"])) < 1e-6
    # ciclo siguiente: el ask del SÍ baja a 0.41 (se llena); la probabilidad del NO cae a 0.72 (se cancela)
    c.ahora = t0 + timedelta(minutes=15)
    c.libros["tokY"] = Libro("tokY", [(0.39, 100)], [(0.41, 30)], 0.41, 0.01, None)
    c.predicciones["E1"]["q_mezcla"] = [0.60, 0.28]
    r = c._ordenes([])
    assert r["llenadas"] == 1 and r["canceladas"] == 1 and r["pendientes"] == 0
    t = c.papel_pasivo[0]
    assert t["estrategia"] == "pasiva" and t["precio_medio"] == 0.41 and t["comision_por_accion"] == 0.0
    assert c.registro_orden[("M1", "YES")]["estado"] == "llenada"
    assert c.registro_orden[("M2", "NO")]["estado"] == "cancelada"
    # liquidación con el resultado oficial: gana el SÍ de 48-49°F
    c.eventos_reg["E1"]["resultado_oficial"] = {"label": "48-49°F"}
    assert c._liquidar() == 1
    assert abs(t["pnl"] - (t["acciones"] - t["costo_total"])) < 1e-6 and t["acerto"] is True
    # una oferta que nunca se llena vence al terminar el día del evento
    c.ordenes = []
    c.papel_pasivo = []
    c.libros["tokY"] = Libro("tokY", [(0.40, 100)], [(0.45, 100)], 0.42, 0.01, None)
    c._ordenes([(10.0, f1, e, None, None)])
    assert c.ordenes[-1]["estado"] == "pendiente"
    c.ahora = fin + timedelta(minutes=1)
    r = c._ordenes([])
    assert c.ordenes[-1]["estado"] == "vencida" and r["pendientes"] == 0


def _metar_serie(dia_utc0, horas_dec, icao="LFPB"):
    """METAR rutinarios a las hh:00 UTC con temperatura en décimas de °C."""
    from wxedge.metar import parse_metar
    out = []
    for h, dec in horas_dec:
        t = dia_utc0 + timedelta(hours=h)
        signo = "M" if dec < 0 else ""
        tg = f"T{1 if dec < 0 else 0}{abs(dec):03d}0011"
        raw = f"METAR {icao} {t:%d%H%M}Z 27010KT 9999 FEW030 {signo}{abs(round(dec / 10)):02d}/01 Q1015 RMK {tg}"
        out.append(parse_metar(raw, t))
    return out


def test_decision_durante_el_dia():
    """La máxima solo puede subir: lo observado ya decide algunos intervalos antes del cierre."""
    from wxedge.live import obs as obsm
    d0 = datetime(2026, 12, 8, 0, 0, tzinfo=timezone.utc)  # Europe/London = UTC en diciembre
    lst = _metar_serie(d0, [(h, 80 + 10 * min(h, 14)) for h in range(0, 15)] + [(15, 150)])  # sube hasta 22,0 °C a las 14 h
    ex = obsm.extremo_confirmado(lst, "Europe/London", d0.date(), "C", "max", hasta=d0 + timedelta(hours=15, minutes=30))
    assert ex["valor"] == 22 and ex["hora_local"] == "14:00"
    assert obsm.decide_si("21°C", "max", 22) is False        # la máxima ya pasó de 21
    assert obsm.decide_si("22°C", "max", 22) is None         # aún puede subir a 23
    assert obsm.decide_si("20°C or higher", "max", 22) is True
    assert obsm.decide_si("19°C or below", "max", 22) is False
    assert obsm.decide_si("5°C", "min", 3) is False          # la mínima ya bajó de 5
    assert obsm.decide_si("4°C or below", "min", 3) is True
    assert obsm.decide_si("3°C", "min", 3) is None
    # un último informe que salta más de 3 °C no decide nada hasta que lo confirme el siguiente
    lst2 = _metar_serie(d0, [(h, 100) for h in range(0, 12)] + [(12, 150)])
    ex2 = obsm.extremo_confirmado(lst2, "Europe/London", d0.date(), "C", "max", hasta=d0 + timedelta(hours=12, minutes=10))
    assert ex2["valor"] == 10


def test_resultado_oficial_exacto():
    from wxedge.live import polymarket as pm
    mk = lambda t, p, closed=True: {"groupItemTitle": t, "outcomes": '["Yes", "No"]', "outcomePrices": json.dumps([str(p), str(1 - p)]),
                                    "closed": closed, "closedTime": "2026-12-08 16:35:14.304492+00", "automaticallyResolved": True}
    r = pm.resultado_oficial({"markets": [mk("1°C", 0), mk("2°C", 1), mk("3°C", 0)]})
    assert r["label"] == "2°C" and r["cerrado"] == "2026-12-08T16:35:14Z" and r["automatico"] is True
    assert pm.resultado_oficial({"markets": [mk("1°C", 0.005), mk("2°C", 0.995), mk("3°C", 0)]}) is None  # cerrado sin liquidar
    assert pm.resultado_oficial({"markets": [mk("1°C", 0), mk("2°C", 1), mk("3°C", 0, closed=False)]}) is None


def test_liquidacion_por_etapas():
    """Decisión parcial → METAR del día completo → oficial; registra cuándo se supo y si hubo corrección."""
    t0 = datetime(2026, 12, 8, 15, 30, tzinfo=timezone.utc)
    c = pipeline.Ciclo(ahora=t0, http=FakeHttp(t0, []))
    base = {"evento": "E", "acciones": 20.0, "costo_total": 10.0, "estado": "abierta"}
    c.papel = [{**base, "id": "a", "label": "21°C", "lado": "NO"}, {**base, "id": "b", "label": "22°C", "lado": "YES"}]
    c.papel_pasivo = []
    c.eventos_reg = {"E": {"tipo": "max", "unidad": "C", "decision_parcial": {"valor": 22, "hora_local": "14:00"}}}
    assert c._liquidar() == 1
    a, b = c.papel
    assert a["estado"] == "provisional" and a["acerto"] is True and a["fuente_resultado"] == "metar_parcial"
    assert "ya llegó a 22°C" in a["decision"] and b["estado"] == "abierta"
    c.ahora = t0 + timedelta(hours=9)
    c.eventos_reg["E"]["resultado_metar"] = {"label": "23°C", "completo": True, "valor": 23}
    assert c._liquidar() == 2  # b se decide con el día completo; a cambia de fuente
    assert b["acerto"] is False and b["fuente_resultado"] == "metar" and a["resuelta"] == iso(t0)
    c.ahora = t0 + timedelta(hours=10)
    c.eventos_reg["E"]["resultado_oficial"] = {"label": "22°C", "cerrado": "2026-12-09T00:35:10Z"}
    c._liquidar()
    assert b["estado"] == "cerrada" and b["acerto"] is True and b.get("corregida") is True and b["oficial"] == "2026-12-09T00:35:10Z"
    assert a["estado"] == "cerrada" and a["acerto"] is True and not a.get("corregida")


# ---------------------------------------------------------------------------------------------- simulación histórica

LAB_MIN = ["33°F or below"] + [f"{a}-{a + 1}°F" for a in range(34, 50, 2)] + ["50°F or higher"]


def temp_bt(t: datetime) -> float:
    return temp_klga(t) + 3.0 * math.sin(t.toordinal() * 0.9)


class FakeHttpBT:
    """Imita Gamma (eventos cerrados), el historial de precios, Previous Runs con fechas, IEM (METAR y NBS)."""

    def __init__(self):
        self.verdad = {}
        self.llamadas = []

    def pace(self, *a, **k):
        pass

    def _extremo(self, dia, tipo):
        from wxedge.contracts import qualifying_value
        from zoneinfo import ZoneInfo
        ini = datetime(dia.year, dia.month, dia.day, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
        ts = [ini.replace(minute=51) + timedelta(hours=h) for h in range(-1, 25)]
        ts = [t for t in ts if ini <= t < ini + timedelta(days=1)]
        dec = [int(round(temp_bt(t) * 10)) for t in ts]
        return int(qualifying_value(max(dec) if tipo == "max" else min(dec), "F"))

    def _evento(self, dia, tipo):
        from wxedge.contracts import parse_bracket
        labels = LABELS if tipo == "max" else LAB_MIN
        eid = dia.toordinal() * 10 + (1 if tipo == "max" else 2)
        v = self._extremo(dia, tipo)
        ganador = next(lab for lab in labels if parse_bracket(lab).contains(v))
        self.verdad[str(eid)] = (labels, v)
        raw = evento_gamma(eid, dia, [0.1] * len(LABELS), cerrado=True, ganador=ganador)
        if tipo == "min":
            raw["title"] = raw["title"].replace("Highest", "Lowest")
            raw["slug"] = raw["slug"].replace("highest", "lowest")
            mk0 = raw["markets"][0]
            raw["markets"] = [{**mk0, "id": str(7900000 + eid % 1000 * 20 + i), "groupItemTitle": lab,
                               "outcomePrices": json.dumps(["1", "0"] if lab == ganador else ["0", "1"]),
                               "clobTokenIds": json.dumps([f"tokY{eid}_{i}", f"tokN{eid}_{i}"])} for i, lab in enumerate(labels)]
        return raw

    def get(self, url, params=None, expect="json", **kw):
        self.llamadas.append(url)
        p = dict(params) if params is not None else {}
        if "gamma-api" in url:
            if int(p.get("offset", 0)) > 0:
                return []
            dia = datetime.fromisoformat(p["end_date_min"].replace("Z", "+00:00")).date()
            return [self._evento(dia, "max"), self._evento(dia, "min")]
        if "prices-history" in url:
            from wxedge.contracts import parse_bracket
            m = re.match(r"tokY(\d+)_(\d+)", p["market"])
            labels, v = self.verdad[m.group(1)]
            centros = []
            for lab in labels:
                b = parse_bracket(lab)
                centros.append((b.lo if b.lo is not None else b.hi - 1) + 0.5 if (b.lo is None or b.hi is None) else (b.lo + b.hi) / 2)
            w = np.exp(-((np.asarray(centros) - (v + 1.5)) ** 2) / (2 * 2.5 ** 2))
            w = np.clip(w / w.sum(), 0.002, 0.98)
            pr = round(float(w[int(m.group(2))]), 3)
            return {"history": [{"t": t, "p": pr} for t in range(int(p["startTs"]), int(p["endTs"]) + 1, 600)]}
        if "previous-runs" in url:
            a = datetime.fromisoformat(p["start_date"]).replace(tzinfo=timezone.utc)
            b = datetime.fromisoformat(p["end_date"]).replace(tzinfo=timezone.utc) + timedelta(days=1)
            tiempos = [a + timedelta(hours=i) for i in range(int((b - a).total_seconds() // 3600))]
            hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in tiempos]}
            rng = np.random.default_rng(a.toordinal())
            for j, mod in enumerate(p["models"].split(",")):
                for d in (1, 2):
                    hourly[f"temperature_2m_previous_day{d}_{mod}"] = [
                        None if mod == "ncep_nbm_conus" and j % 2 else round(temp_bt(t) - 0.5 + 0.2 * (j % 3) + rng.normal(0, 0.4 * d), 1)
                        for t in tiempos]
            return {"hourly": hourly}
        if "mos.py" in url:
            desde = datetime.strptime(p["sts"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
            hasta = datetime.strptime(p["ets"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
            filas = ["runtime,ftime,model,txn,xnd,station"]
            rt = desde.replace(hour=0, minute=0)
            while rt <= hasta:
                for dd in range(0, 3):
                    dia = (rt + timedelta(days=dd)).date()
                    ft = datetime(dia.year, dia.month, dia.day, tzinfo=timezone.utc) + timedelta(days=1)
                    filas.append(f"{rt:%Y-%m-%d %H:%M:%S},{ft:%Y-%m-%d %H:%M:%S},NBS,{self._extremo(dia, 'max')},2.0,KLGA")
                rt += timedelta(hours=12)
            return "\n".join(filas)
        if "mesonet" in url:
            desde = datetime(int(p["year1"]), int(p["month1"]), int(p["day1"]), tzinfo=timezone.utc)
            hasta = datetime(int(p["year2"]), int(p["month2"]), int(p["day2"]), tzinfo=timezone.utc)
            filas = ["station,valid,metar"]
            t = desde.replace(minute=51)
            while t < hasta:
                filas.append(f"LGA,{t.strftime('%Y-%m-%d %H:%M')},{metar_linea(t, int(round(temp_bt(t) * 10)))[6:]}")
                t += timedelta(hours=1)
            return "\n".join(filas)
        if url.endswith("/stationinfo"):
            return [{"icaoId": "KLGA", "lat": 40.77945, "lon": -73.88027, "elev": 9, "site": "La Guardia", "country": "US"}]
        if url.startswith("https://api.open-meteo.com") and p.get("timezone") == "auto":
            return {"timezone": "America/New_York"}
        raise HttpError(f"sin simulación para {url}")


def test_backtest_extremo_a_extremo():
    from datetime import date
    from wxedge.live import backtest as bt
    from wxedge.live.store import escribir_json, leer_json
    est = leer_json(TMP / "data" / "estado" / "estaciones.json", {}) or {}
    est["KLGA"] = {"lat": 40.77945, "lon": -73.88027, "tz": "America/New_York", "pais": "US"}
    escribir_json(TMP / "data" / "estado" / "estaciones.json", est)
    fake = FakeHttpBT()
    res = bt.ejecutar(dias=6, hasta=date(2026, 11, 28), http=fake, presupuesto_min=30, hilos=2, tipos=("max", "min"))
    cob = res["cobertura"]
    assert cob["eventos"] == 12 and cob["eventos_evaluados"] == 12, cob
    assert res["acuerdo_metar_oficial"]["aviationweather"]["coinciden"] == res["acuerdo_metar_oficial"]["aviationweather"]["n"] == 12
    cortes = {(s["corte"], s["tipo"]) for s in res["puntajes"]}
    assert {("vispera", "max"), ("mediodia", "min"), ("vispera", "todos")} <= cortes
    v = next(s for s in res["puntajes"] if s["corte"] == "vispera" and s["tipo"] == "todos")
    assert v["n"] == 12 and v["log_modelo"] < v["log_mercado"]  # el modelo sintético conoce la curva real
    filas = [json.loads(x) for x in __import__("gzip").open(TMP / "data" / "backtest" / "eventos.jsonl.gz", "rt")]
    assert all(f["edad_min"] <= 10 for f in filas if f["estado"] == "ok")
    assert (TMP / "data" / "backtest" / "resumen.json").exists() and (TMP / "data" / "backtest" / "eventos.jsonl.gz").exists()
    assert res["veredicto"] and all("texto" in x for x in res["veredicto"])
    # la segunda pasada usa la caché: no vuelve a pedir precios ni tramos cerrados
    n0 = len(fake.llamadas)
    bt.ejecutar(dias=6, hasta=date(2026, 11, 28), http=fake, presupuesto_min=30, hilos=2, tipos=("max", "min"))
    assert not any("prices-history" in u for u in fake.llamadas[n0:])
    # cortes en hora local
    c = bt.cortes_utc(date(2026, 11, 20), "America/New_York")
    assert iso(c["vispera"]) == "2026-11-20T03:00:00Z" and iso(c["mediodia"]) == "2026-11-20T17:00:00Z"


def test_backtest_sin_mirar_el_futuro():
    """La calibración para el día D no cambia si se alteran las observaciones de D en adelante."""
    from datetime import date
    from wxedge.live import backtest as bt
    fake = FakeHttpBT()
    st = {"lat": 40.77945, "lon": -73.88027, "tz": "America/New_York", "pais": "US"}
    hoy = date(2026, 12, 9)
    datos = bt.datos_estacion(fake, "KLGA", st, date(2026, 9, 20), date(2026, 11, 20), hoy, True)
    D = date(2026, 11, 10)
    c1 = bt.Estacion("KLGA", st, datos).calibracion(D)
    alterado = {**datos, "metar": [[v, re.sub(r" T0(\d{3})", lambda m: f" T0{min(999, int(m.group(1)) + 150):03d}", raw)]
                                   if v >= "2026-11-10 05:00" else [v, raw] for v, raw in datos["metar"]]}  # 00:00 hora local
    c2 = bt.Estacion("KLGA", st, alterado).calibracion(D)
    assert c1 and json.dumps(c1, sort_keys=True) == json.dumps(c2, sort_keys=True)
    c3 = bt.Estacion("KLGA", st, alterado).calibracion(D + timedelta(days=3))
    assert json.dumps(c3, sort_keys=True) != json.dumps(c1, sort_keys=True)


def test_metar_media_hora_de_iem():
    """IEM marca como especiales los METAR de media hora: se recuperan por el horario de la estación."""
    from wxedge.live import weather
    base = datetime(2026, 11, 1, tzinfo=timezone.utc)
    filas = []
    for h in range(48):
        for mm in (20, 50):  # estación europea: cada 30 minutos
            t = base + timedelta(hours=h, minutes=mm)
            filas.append([t.strftime("%Y-%m-%d %H:%M"), f"EGLC {t:%d%H%M}Z 27010KT 9999 FEW030 10/05 Q1015"])
    t = base + timedelta(hours=5, minutes=7)
    filas.append([t.strftime("%Y-%m-%d %H:%M"), f"EGLC {t:%d%H%M}Z 27025G40KT 3000 TSRA 12/05 Q1012"])
    obs = weather.obs_de_filas(filas)
    assert sum(o.report_type == "METAR" for o in obs) == 96 and [o.obs_time_utc.minute for o in obs if o.report_type == "SPECI"] == [7]
    # estación de EE. UU.: rutinario a :51 y especiales sueltos
    filas = [[(base + timedelta(hours=h, minutes=51)).strftime("%Y-%m-%d %H:%M"),
              f"KLGA {(base + timedelta(hours=h, minutes=51)):%d%H%M}Z 29010KT 10SM FEW060 08/01 A2981 RMK AO2 T00830011"] for h in range(48)]
    for mm in (13, 37):
        t = base + timedelta(hours=7, minutes=mm)
        filas.append([t.strftime("%Y-%m-%d %H:%M"), f"KLGA {t:%d%H%M}Z 29010KT 2SM BR 09/08 A2981 RMK AO2 T00900080"])
    obs = weather.obs_de_filas(filas)
    assert sum(o.report_type == "SPECI" for o in obs) == 2 and sum(o.report_type == "METAR" for o in obs) == 48


def test_regla_de_produccion():
    """Con la regla aprobada salen entradas dentro de la ventana; sin aprobación, ninguna."""
    from dataclasses import replace
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo
    from wxedge.live import estrategia as estm
    from wxedge.live.polymarket import Libro
    from wxedge.contracts import parse_bracket
    t0 = datetime(2026, 12, 10, 16, 0, tzinfo=timezone.utc)  # 11:00 en Nueva York
    c = pipeline.Ciclo(ahora=t0, http=FakeHttp(t0, []))
    c.papel, c.papel_pasivo, c.ordenes = [], [], []
    c.est = replace(estm.ESTRATEGIA, peso_modelo=0.5)
    c.estaciones = {"KLGA": {"tz": "America/New_York"}}
    c.calib = {"KLGA": {"v1": {"max": {"blend": {"n1": 30}}}}}
    labels = ["45°F or below", "46-47°F", "48-49°F", "50-51°F", "52°F or higher"]
    precios = [0.05, 0.20, 0.45, 0.25, 0.05]
    mercados = [SimpleNamespace(id=f"M{i}", label=l, token_yes=f"T{i}", closed=False, bracket=parse_bracket(l)) for i, l in enumerate(labels)]
    e = SimpleNamespace(id="E", icao="KLGA", tipo="max", fecha=t0.date(), mercados=mercados, ciudad="NYC", unidad="F", titulo="t")
    pred = SimpleNamespace(probs=[0.01, 0.04, 0.15, 0.70, 0.10], plazo=0, sd_c=1.0)
    ini = datetime(2026, 12, 10, tzinfo=ZoneInfo("America/New_York"))
    c.predicciones = {"E": {"evento": e, "pred": pred, "fin": ini + timedelta(days=1), "inicio": ini, "version": "v1-mezcla",
                            "snap": {"mercado": precios}}}
    c.libros = {f"T{i}": Libro(f"T{i}", [(round(p - 0.01, 2), 500)], [(round(p + 0.01, 2), 500)], p, 0.01, None) for i, p in enumerate(precios)}
    c.aprobacion = {"aprobada": False, "opera": True, "estado": "en_prueba", "criterios": []}
    r = c.senales_y_papel()
    assert r["candidatas"] >= 1 and r["papel_abiertas_nuevas"] >= 1
    t = c.papel[0]
    assert t["label"] == "50-51°F" and t["lado"] == "YES" and t["precio_medio"] == 0.26
    assert c.predicciones["E"]["q_mezcla"][3] > 0.26 + c.est.ev_min
    assert c.cerca and all(x["falta"] >= 0 for x in c.cerca) and c.cerca == sorted(c.cerca, key=lambda x: x["falta"])
    # fuera de la ventana (7:00 local) no hay entradas
    c.ahora = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    c.papel = []
    assert c.senales_y_papel()["candidatas"] == 0
    # sin aprobación: tampoco
    c.ahora, c.papel = t0, []
    c.aprobacion = {"aprobada": False, "opera": False, "estado": "descartada", "criterios": []}
    r = c.senales_y_papel()
    assert r["candidatas"] == 0 and r["papel_abiertas_nuevas"] == 0 and not c.papel


def test_aprobacion_de_la_regla():
    from wxedge.live import estrategia as estm
    v = estm.ESTRATEGIA.version
    mal = {"estrategia": {"reglas": {"version": v}, "prueba": {"entradas": 40, "dias": 12, "roi": 0.1, "ic_roi": [-0.05, 0.3]}}}
    bien = {"estrategia": {"reglas": {"version": v}, "prueba": {"entradas": 150, "dias": 15, "roi": 0.06, "ic_roi": [0.01, 0.12]}}}
    otra = {"estrategia": {"reglas": {"version": "vieja"}, "prueba": {"entradas": 150, "dias": 15, "roi": 0.06, "ic_roi": [0.01, 0.12]}}}
    assert not estm.aprobacion(mal)["aprobada"] and estm.aprobacion(bien)["aprobada"]
    assert not estm.aprobacion(otra)["aprobada"] and not estm.aprobacion(None)["aprobada"]
    prueba = {"estrategia": {"reglas": {"version": v}, "ajuste": {"roi": 0.12}, "prueba": {"entradas": 20, "dias": 11, "roi": 0.39, "ic_roi": [0.16, 0.6]}}}
    pierde = {"estrategia": {"reglas": {"version": v}, "ajuste": {"roi": -0.05}, "prueba": {"entradas": 20, "dias": 11, "roi": 0.39, "ic_roi": [0.16, 0.6]}}}
    a = estm.aprobacion(prueba)
    assert a["estado"] == "en_prueba" and a["opera"] and not a["aprobada"]
    assert estm.aprobacion(pierde)["estado"] == "descartada" and not estm.aprobacion(pierde)["opera"]
    assert estm.aprobacion(None)["estado"] == "sin_evaluar"
