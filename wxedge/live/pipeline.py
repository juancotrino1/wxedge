"""Ciclo de producción: se ejecuta cada 15 minutos (GitHub Actions).

Etapas: eventos de Polymarket -> estaciones -> METAR -> pronósticos -> calibración -> libros ->
predicciones -> señales -> operación en papel -> resolución -> puntajes -> tablero.
Cada etapa registra sus errores sin detener las demás.
"""
from __future__ import annotations

import math
import time
import traceback
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from .. import ev as evm
from ..contracts import bracket_index, normalize_market_probs, parse_bracket
from ..metar import MetarObs
from . import estrategia as estm
from . import model, obs, polymarket, weather
from .config import DATA, MODEL_VERSION, MODEL_VERSION_RESPALDO, PARAMS
from .http import Http, HttpError
from .store import MetarStore, agregar_jsonl, escribir_json, leer_json

Z = 1.2816  # cuantil 90 % unilateral
CAL_VERSION = 3  # 2: v1 + filtro de picos METAR + errores recortados; 3: METAR de media hora de IEM


def iso(d: datetime) -> str:
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def _precio_max(q: float, q_bajo: float, fee_rate: float, ev_min: float = 0.03) -> float | None:
    """Precio más alto al que la entrada sigue pasando los filtros (EV neto ≥ 3 c y EV con margen > 0)."""
    m = min(q - ev_min, q_bajo)
    if m <= 0:
        return None
    p = m - fee_rate * m * (1 - m)
    paso = 0.001 if p < 0.05 or p > 0.95 else 0.01
    return round(math.floor(p / paso + 1e-9) * paso, 3)


class Ciclo:
    def __init__(self, ahora: datetime | None = None, http: Http | None = None):
        self.ahora = ahora or datetime.now(timezone.utc)
        self.t0 = time.monotonic()
        self.http = http or Http()
        self.p = PARAMS
        self.salud = {"inicio": iso(self.ahora), "version": MODEL_VERSION, "etapas": {}, "avisos": [], "errores": []}
        self.eventos_reg: dict = leer_json(DATA / "estado" / "eventos.json", {}) or {}
        self.estaciones: dict = leer_json(DATA / "estado" / "estaciones.json", {}) or {}
        self.calib: dict = leer_json(DATA / "estado" / "calibracion.json", {}) or {}
        self.papel: list = leer_json(DATA / "estado" / "papel.json", []) or []
        self.ordenes: list = leer_json(DATA / "estado" / "ordenes.json", []) or []
        self.papel_pasivo: list = leer_json(DATA / "estado" / "papel_pasivo.json", []) or []
        self.metar_store = MetarStore()
        self.eventos_vivos: list[polymarket.Evento] = []
        self.polymarket_ok = None
        self.libros: dict = {}
        self.predicciones: dict[str, dict] = {}
        self.senales: list[dict] = []
        self.obs: dict = {}
        self.ens: dict = {}
        self.det: dict = {}
        self.nbs: dict = {}
        self.modeladas: list[str] = []
        self.necesitan_metar: list[str] = []
        self.seg_stats: dict = {}
        self.registro_senal: dict = {}
        self.senales_vistas: dict = {}
        self.punto_capital: dict | None = None
        self.resumen_ordenes: dict = {}
        self.registro_orden: dict = {}
        self.cerca: list = []
        self.est = estm.ESTRATEGIA
        self.aprobacion = estm.aprobacion(leer_json(DATA / "backtest" / "resumen.json", None), self.est)
        self._migrar_estrategia()

    def _migrar_estrategia(self):
        """Si cambiaron las reglas, el registro en papel anterior se archiva y el nuevo empieza de cero."""
        f = DATA / "estado" / "estrategia.json"
        actual = leer_json(f, {}) or {}
        if actual.get("version") == self.est.version:
            return
        if self.papel or self.papel_pasivo or self.ordenes:
            dest = DATA / "archivo" / f"{self.ahora:%Y-%m-%d}-{actual.get('version') or 'reglas-anteriores'}"
            dest.mkdir(parents=True, exist_ok=True)
            for nombre in ("papel.json", "papel_pasivo.json", "ordenes.json", "capital.jsonl", "senales.json", "inicio.json"):
                src = DATA / "estado" / nombre
                if src.exists():
                    src.replace(dest / nombre)

            def res(lista):
                liq = [t for t in lista if t["estado"] in ("cerrada", "provisional")]
                return {"entradas": len(lista), "resueltas": len(liq), "acertadas": sum(bool(t.get("acerto")) for t in liq),
                        "pnl_resueltas": round(sum(t.get("pnl") or 0 for t in liq), 2)}
            escribir_json(dest / "resumen.json", {"archivado": iso(self.ahora), "version": actual.get("version"),
                                                 "compra_inmediata": res(self.papel), "orden_limite": res(self.papel_pasivo)})
            escribir_json(DATA / "estado" / "archivo.json", {"ruta": str(dest.relative_to(DATA)), "archivado": iso(self.ahora),
                                                             "compra_inmediata": res(self.papel), "orden_limite": res(self.papel_pasivo)})
        self.papel, self.papel_pasivo, self.ordenes = [], [], []
        escribir_json(DATA / "estado" / "inicio.json", {"desde": iso(self.ahora), "motivo": f"reglas {self.est.version}"})
        escribir_json(f, {"version": self.est.version, "desde": iso(self.ahora), "anterior": actual.get("version")})

    # ---------------------------------------------------------------- utilidades
    def queda(self) -> float:
        return self.p.limite_segundos - (time.monotonic() - self.t0)

    def etapa(self, nombre, fn):
        t = time.monotonic()
        try:
            res = fn()
            self.salud["etapas"][nombre] = {"ok": True, "s": round(time.monotonic() - t, 1), **(res or {})}
        except Exception as e:  # noqa: BLE001 — una etapa no debe tumbar el ciclo
            self.salud["etapas"][nombre] = {"ok": False, "s": round(time.monotonic() - t, 1), "error": f"{type(e).__name__}: {e}"[:400]}
            self.salud["errores"].append({"etapa": nombre, "error": f"{type(e).__name__}: {e}"[:400],
                                          "traza": traceback.format_exc()[-1500:]})

    def aviso(self, txt: str):
        if txt and txt not in self.salud["avisos"] and len(self.salud["avisos"]) < 40:
            self.salud["avisos"].append(txt[:300])

    # ---------------------------------------------------------------- 1. eventos
    def _eventos_del_registro(self) -> list[polymarket.Evento]:
        out = []
        hoy = self.ahora.date()
        for r in self.eventos_reg.values():
            f = date.fromisoformat(r["fecha"])
            if r.get("resultado_oficial") or not (hoy - timedelta(days=1) <= f <= hoy + timedelta(days=self.p.dias_adelante)):
                continue
            mercados = []
            for mk, pr in zip(r["mercados"], r.get("precios") or [None] * len(r["mercados"])):
                mercados.append(polymarket.Mercado(id=mk["id"], label=mk["label"], bracket=parse_bracket(mk["label"]),
                                                   token_yes=mk.get("yes"), token_no=mk.get("no"), precio_yes=pr,
                                                   tick=None, min_size=None, closed=False, accepting=None))
            out.append(polymarket.Evento(
                id=r["id"], slug=r["slug"], titulo=r["titulo"], tipo=r["tipo"], icao=r["icao"], ciudad=r["ciudad"],
                fecha=f, unidad=r["unidad"], mercados=mercados, end_date=parse_iso(r.get("end_date")), closed=False,
                volumen=r.get("volumen") or 0.0, liquidez=r.get("liquidez") or 0.0, fuente=r.get("fuente", ""),
                avisos=list(r.get("avisos") or [])))
        return out

    def cargar_eventos(self):
        meta = leer_json(DATA / "estado" / "descubrimiento.json", {}) or {}
        ult = parse_iso(meta.get("ultimo"))
        if ult and (self.ahora - ult).total_seconds() < 55 * 60 and self.eventos_reg:
            self.eventos_vivos = [e for e in self._eventos_del_registro() if e.icao and e.tipo in self.est.tipos]
            return {"origen": "registro", "con_estacion": len(self.eventos_vivos)}
        try:
            evs, av = polymarket.listar_eventos(self.http, self.ahora, dias_atras=2,
                                                dias_adelante=self.p.dias_adelante + 1)
            self.polymarket_ok = True
        except HttpError as e:
            self.polymarket_ok = False
            self.eventos_vivos = [e for e in self._eventos_del_registro() if e.icao and e.tipo in self.est.tipos]
            raise RuntimeError(f"Polymarket no respondió: {e}") from e
        escribir_json(DATA / "estado" / "descubrimiento.json", {"ultimo": iso(self.ahora), "eventos": len(evs)})
        for a in av:
            self.aviso(a)
        evs = [e for e in evs if e.tipo in self.est.tipos]  # las mínimas casi no se negocian: no se siguen
        for e in evs:
            if e.icao is None:
                self.aviso(f"sin estación identificada: {e.titulo}")
                continue
            r = self.eventos_reg.get(e.id, {})
            r.update({
                "id": e.id, "slug": e.slug, "titulo": e.titulo, "tipo": e.tipo, "ciudad": e.ciudad,
                "icao": e.icao, "fecha": e.fecha.isoformat(), "unidad": e.unidad,
                "labels": [m.label for m in e.mercados],
                "mercados": [{"id": m.id, "label": m.label, "yes": m.token_yes, "no": m.token_no} for m in e.mercados],
                "precios": [m.precio_yes for m in e.mercados],
                "end_date": iso(e.end_date) if e.end_date else None, "volumen": round(e.volumen, 2),
                "liquidez": round(e.liquidez, 2), "fuente": e.fuente, "avisos": e.avisos,
                "ultima_vez": iso(self.ahora),
            })
            r.setdefault("primera_vez", iso(self.ahora))
            self.eventos_reg[e.id] = r
        hoy = self.ahora.date()
        self.eventos_vivos = [e for e in evs if e.icao and e.tipo in self.est.tipos
                              and hoy - timedelta(days=1) <= e.fecha <= hoy + timedelta(days=self.p.dias_adelante)]
        return {"origen": "polymarket", "eventos": len(evs), "con_estacion": len(self.eventos_vivos)}

    # ---------------------------------------------------------------- 2. estaciones
    def preparar_estaciones(self):
        # volumen total de eventos abiertos por estación -> prioridad
        vol: dict[str, float] = {}
        for e in self.eventos_vivos:
            vol[e.icao] = vol.get(e.icao, 0.0) + e.volumen + 1.0
        # estaciones con eventos pendientes de resolver también necesitan METAR
        pend = {r["icao"] for r in self.eventos_reg.values() if not r.get("resultado_oficial") and r.get("icao")}
        orden = sorted(vol, key=lambda k: -vol[k])
        self.modeladas = orden[: self.p.max_estaciones]
        self.necesitan_metar = sorted(set(self.modeladas) | pend)
        nuevas = [k for k in self.necesitan_metar if k not in self.estaciones]
        if nuevas:
            info = weather.estaciones_awc(self.http, nuevas)
            sin_tz = [k for k in nuevas if k in info]
            if sin_tz:
                tzs = weather.zonas_horarias(self.http, [(info[k]["lat"], info[k]["lon"]) for k in sin_tz])
                for k, tz in zip(sin_tz, tzs):
                    if tz:
                        self.estaciones[k] = {**info[k], "tz": tz}
            for k in nuevas:
                if k not in self.estaciones:
                    self.aviso(f"no se encontraron coordenadas o zona horaria para {k}")
        self.modeladas = [k for k in self.modeladas if k in self.estaciones]
        self.necesitan_metar = [k for k in self.necesitan_metar if k in self.estaciones]
        return {"modeladas": len(self.modeladas), "con_metar": len(self.necesitan_metar),
                "fuera_del_limite": max(0, len(orden) - self.p.max_estaciones)}

    # ---------------------------------------------------------------- 3. METAR
    def actualizar_metar(self):
        hoy = self.ahora.date()
        self.obs = self.metar_store.cargar(hoy - timedelta(days=self.p.dias_seguimiento + 2), hoy + timedelta(days=1))
        # cuánto hay que pedir: lo que falte desde el último METAR guardado (máximo 30 h)
        grupos: dict[int, list[str]] = {}
        for k in self.necesitan_metar:
            ult = self.metar_store.ultimo(self.obs, k)
            horas = 30 if ult is None else int(min(30, max(2, math.ceil((self.ahora - ult).total_seconds() / 3600) + 1)))
            grupos.setdefault(horas, []).append(k)
        nuevos, total = 0, 0
        for horas, ks in grupos.items():
            lst, av = weather.metar_awc(self.http, ks, horas, self.ahora)
            for a in av:
                self.aviso(a)
            total += len(lst)
            nuevos += self.metar_store.agregar(lst)
        self.obs = self.metar_store.cargar(hoy - timedelta(days=self.p.dias_seguimiento + 2), hoy + timedelta(days=1))
        # precisión de cada estación: con grupo T (décimas) o solo enteros
        for k in self.necesitan_metar:
            rut = [o for o in self.obs.get(k, []) if o.report_type != "SPECI"][-48:]
            if rut:
                frac = sum(o.temp_tenths_c is not None for o in rut) / len(rut)
                self.estaciones[k]["escala"] = "tenths" if frac >= 0.5 else "whole"
                self.estaciones[k]["fraccion_grupo_t"] = round(frac, 2)
                self.estaciones[k]["ultimo_metar"] = iso(max(o.obs_time_utc for o in rut))
        return {"recibidos": total, "nuevos": nuevos}

    # ---------------------------------------------------------------- 4. pronósticos
    def actualizar_pronosticos(self):
        self.ens: dict[str, dict] = {}
        pedidos, errores = 0, 0
        for k in self.modeladas:
            path = DATA / "pronosticos" / f"{k}.json"
            cache = leer_json(path)
            edad_h = None
            if cache and cache.get("pedido"):
                edad_h = (self.ahora - parse_iso(cache["pedido"])).total_seconds() / 3600
            if cache and edad_h is not None and edad_h < self.p.ens_refresco_h:
                self.ens[k] = cache
                continue
            if self.queda() < 200:
                if cache:
                    self.ens[k] = cache
                continue
            st = self.estaciones[k]
            try:
                data = weather.ensemble(self.http, st["lat"], st["lon"], self.p.ens_modelos)
                pedidos += 1
            except HttpError as e:
                errores += 1
                self.aviso(f"pronóstico {k}: {e}")
                if cache:
                    self.ens[k] = cache
                continue
            if not data.get("modelos"):
                errores += 1
                continue
            data["pedido"] = iso(self.ahora)
            escribir_json(path, data)
            self.ens[k] = data
        return {"pedidos": pedidos, "errores": errores, "disponibles": len(self.ens)}

    def _es_eeuu(self, k: str) -> bool:
        return k.startswith("K") and (self.estaciones.get(k, {}).get("pais") in ("US", "", None))

    def actualizar_deterministas(self):
        self.det: dict[str, dict] = {}
        self.nbs: dict[str, list] = {}
        pedidos = nbs_pedidos = errores = 0
        for k in self.modeladas:
            st = self.estaciones[k]
            path = DATA / "pronosticos" / f"{k}_det.json"
            cache = leer_json(path)
            edad = (self.ahora - parse_iso(cache["pedido"])).total_seconds() / 3600 if cache and cache.get("pedido") else None
            if cache and edad is not None and edad < self.p.det_refresco_h:
                self.det[k] = cache
            elif self.queda() > 220:
                try:
                    data = weather.deterministas(self.http, st["lat"], st["lon"], self.p.det_modelos)
                    data["pedido"] = iso(self.ahora)
                    escribir_json(path, data)
                    self.det[k] = data
                    pedidos += 1
                except HttpError as e:
                    errores += 1
                    self.aviso(f"deterministas {k}: {e}")
                    if cache:
                        self.det[k] = cache
            elif cache:
                self.det[k] = cache
            if not self._es_eeuu(k):
                continue
            pn = DATA / "pronosticos" / f"{k}_nbs.json"
            cn = leer_json(pn)
            edad = (self.ahora - parse_iso(cn["pedido"])).total_seconds() / 3600 if cn and cn.get("pedido") else None
            filas = cn.get("filas") if cn else None
            if (not cn or edad is None or edad >= self.p.nbs_refresco_h) and self.queda() > 200:
                try:
                    nuevas = weather.nbs_iem(self.http, k, self.ahora - timedelta(hours=20), self.ahora)
                    filas = [{"runtime": iso(f["runtime"]), "ftime": iso(f["ftime"]), "txn": f["txn"], "xnd": f["xnd"]} for f in nuevas]
                    escribir_json(pn, {"pedido": iso(self.ahora), "filas": filas})
                    nbs_pedidos += 1
                except HttpError as e:
                    self.aviso(f"NBS {k}: {e}")
            if filas:
                self.nbs[k] = [{"runtime": parse_iso(f["runtime"]), "ftime": parse_iso(f["ftime"]), "txn": f["txn"], "xnd": f["xnd"]} for f in filas]
        return {"pedidos": pedidos, "nbs": nbs_pedidos, "errores": errores, "estaciones": len(self.det)}

    # ---------------------------------------------------------------- 5. calibración
    def calibrar(self):
        hechas = 0
        pendientes = []
        for k in self.modeladas:
            c = self.calib.get(k)
            if c and c.get("cal_version") == CAL_VERSION and c.get("fecha") and (self.ahora - parse_iso(c["fecha"])).total_seconds() / 3600 < self.p.calib_refresco_h:
                continue
            if c and c.get("cal_version") != CAL_VERSION:
                pendientes.insert(0, k)  # calibraciones de una versión anterior: primero
                continue
            pendientes.append(k)
        for k in pendientes[: self.p.calib_por_ciclo]:
            if self.queda() < 150:
                break
            st = self.estaciones[k]
            hasta = self.ahora.date()
            desde = hasta - timedelta(days=self.p.calib_dias + 1)
            modelos = tuple(dict.fromkeys(self.p.det_modelos + self.p.calib_modelos))
            try:
                prev = weather.previous_runs(self.http, st["lat"], st["lon"], modelos, self.p.calib_dias)
                hist = weather.metar_iem(self.http, k, desde, hasta, self.ahora)
            except HttpError as e:
                self.aviso(f"calibración {k}: {e}")
                continue
            nbs_hist = None
            if self._es_eeuu(k):
                try:
                    nbs_hist = weather.nbs_iem(self.http, k, datetime(desde.year, desde.month, desde.day, tzinfo=timezone.utc) - timedelta(days=2), self.ahora)
                except HttpError as e:
                    self.aviso(f"NBS histórico {k}: {e}")
            diarios = {}
            d = desde
            while d < hasta:
                vals = {}
                for tipo in ("max", "min"):
                    ex = obs.extremo_del_dia(hist, st["tz"], d, "C", tipo)
                    if ex["completo"] and ex["decimas"] is not None:
                        vals[tipo] = ex["decimas"] / 10.0
                if vals:
                    diarios[d] = vals
                d += timedelta(days=1)
            prev_v0 = {"t": prev["t"], **{d: {m: v for m, v in prev.get(d, {}).items() if m in self.p.calib_modelos} for d in ("d1", "d2")}}
            res = model.calibrar(prev_v0, diarios, st["tz"])
            try:
                v1 = model.calibrar_v1(prev, diarios, st["tz"], nbs_hist)
            except Exception as e:  # noqa: BLE001 — si v1 falla, la estación sigue con v0
                self.aviso(f"calibración v1 {k}: {type(e).__name__}: {e}")
                v1 = {}
            self.calib[k] = {"fecha": iso(self.ahora), "cal_version": CAL_VERSION, "dias_obs": len(diarios), **res, "v1": v1}
            hechas += 1
        return {"calibradas": hechas, "pendientes": max(0, len(pendientes) - hechas)}

    # ---------------------------------------------------------------- 6. libros
    def cargar_libros(self):
        tokens = []
        for eid, d in self.predicciones.items():
            e, pred = d["evento"], d["pred"]
            for i, m in enumerate(e.mercados):
                if not m.token_yes or m.closed:
                    continue
                pr = m.precio_yes
                if pred.probs[i] >= 0.001 or pr is None or 0.002 < pr < 0.998:
                    tokens.append(m.token_yes)
        try:
            self.libros, av = polymarket.libros(self.http, tokens)
        except HttpError as e:
            self.polymarket_ok = False
            raise RuntimeError(f"CLOB no respondió: {e}") from e
        if tokens and not self.libros:
            self.polymarket_ok = False
        elif self.libros:
            self.polymarket_ok = True
        for a in av:
            self.aviso(a)
        # resumen compacto para el historial (solo intervalos activos):
        # [id de mercado, mejor bid, mejor ask, acciones al bid, acciones al ask, $ a 2 c del bid, $ a 2 c del ask, último]
        mercado_de = {m.token_yes: m.id for d in self.predicciones.values() for m in d["evento"].mercados if m.token_yes}
        filas = []
        for t, lb in self.libros.items():
            if lb.best_bid is None and lb.best_ask is None:
                continue
            if (lb.best_ask or 1) <= 0.002 or (lb.best_bid or 0) >= 0.998:
                continue
            filas.append([mercado_de.get(t, t), lb.best_bid, lb.best_ask,
                          round(lb.bids[0][1]) if lb.bids else None, round(lb.asks[0][1]) if lb.asks else None,
                          round(sum(p * s for p, s in lb.bids if p >= (lb.best_bid or 0) - 0.02)),
                          round(evm.depth_within(lb.asks, 0.02)), lb.last])
        if filas:
            hora = self.ahora.strftime("%H")
            agregar_jsonl(DATA / "libros" / self.ahora.date().isoformat() / f"{hora}.jsonl",
                          [{"ts": iso(self.ahora), "campos": ["mercado", "bid", "ask", "acc_bid", "acc_ask", "usd_bid_2c", "usd_ask_2c", "ultimo"],
                            "libros": filas}])
        # completa el mercado en cada predicción y guarda los registros
        filas_log = []
        for eid, d in self.predicciones.items():
            e, snap = d["evento"], d["snap"]
            snap.update(self._mercado(e))
            reg = self.eventos_reg[eid]
            reg["pred_ultima"] = snap
            zona = ZoneInfo(self.estaciones[e.icao]["tz"])
            if self.ahora < d["inicio"]:
                reg["pred_vispera"] = snap
            elif self.ahora.astimezone(zona).hour < 12:
                reg["pred_mediodia"] = snap
            filas_log.append({"ts": snap["ts"], "ev": eid, "q": snap["q"], "m": snap["mercado"],
                              "obs": snap["obs"], "mu": snap["media"], "sd": snap["sd"]})
        agregar_jsonl(DATA / "predicciones" / f"{self.ahora.date().isoformat()}.jsonl", filas_log)
        return {"tokens": len(tokens), "libros": len(self.libros)}

    # ---------------------------------------------------------------- 7. predicciones
    def _error_actual(self, k: str, ens: dict) -> float | None:
        rut = [o for o in self.obs.get(k, []) if o.report_type != "SPECI" and o.value_tenths is not None]
        if not rut:
            return None
        ult = max(rut, key=lambda o: o.obs_time_utc)
        if (self.ahora - ult.obs_time_utc).total_seconds() > 3 * 3600:
            return None
        t = np.asarray(ens["t"])
        i = int(np.argmin(np.abs(t - ult.obs_time_utc.timestamp())))
        if abs(t[i] - ult.obs_time_utc.timestamp()) > 5400:
            return None
        medias = []
        for filas in ens["modelos"].values():
            col = [f[i] for f in filas if i < len(f) and f[i] is not None]
            if col:
                medias.append(float(np.mean(col)))
        if not medias:
            return None
        return ult.value_tenths / 10.0 - float(np.mean(medias))

    def predecir(self):
        hechas, sin_datos, v1n = 0, 0, 0
        for e in self.eventos_vivos:
            k = e.icao
            if k not in self.modeladas or (k not in self.ens and k not in self.det):
                continue
            st = self.estaciones[k]
            zona = ZoneInfo(st["tz"])
            inicio = datetime(e.fecha.year, e.fecha.month, e.fecha.day, tzinfo=zona)
            fin = inicio + timedelta(days=1)
            if self.ahora >= fin:
                continue  # el día ya terminó: queda la resolución
            ens = self.ens.get(k)
            ext_dia = weather.extremos_diarios(ens, inicio.astimezone(timezone.utc), fin.astimezone(timezone.utc), e.tipo) if ens else {}
            obs_dec, ext_resto, err = None, None, None
            ex = {}
            if self.ahora >= inicio:
                ex = obs.extremo_del_dia(self.obs.get(k, []), st["tz"], e.fecha, e.unidad, e.tipo, hasta=self.ahora)
                obs_dec = ex["decimas"]
                if ex.get("descartados"):
                    self.aviso(f"{k} {e.fecha}: dato sospechoso descartado {ex['descartados']}")
                if ens:
                    ext_resto = weather.extremos_diarios(ens, inicio.astimezone(timezone.utc), fin.astimezone(timezone.utc),
                                                         e.tipo, desde_utc=self.ahora)
                    err = self._error_actual(k, ens)
            pred, version = None, MODEL_VERSION_RESPALDO
            det = self.det.get(k)
            if det and (self.calib.get(k) or {}).get("v1", {}).get(e.tipo):
                ini_u, fin_u = inicio.astimezone(timezone.utc), fin.astimezone(timezone.utc)
                ext_det = {m: weather.extremo_det(det, m, ini_u, fin_u, e.tipo) for m in det["modelos"]}
                nb = weather.nbs_para(self.nbs.get(k, []), e.fecha, e.tipo)
                if nb is not None:
                    ext_det["NBS"] = nb[0]
                vals = [v for vs in ext_dia.values() for v in vs]
                ens_sd = float(np.std(vals)) if len(vals) > 5 else None
                ext_r = val_a = t_obs = None
                if self.ahora >= inicio:
                    ext_r = {m: weather.extremo_det(det, m, ini_u, fin_u, e.tipo, desde_utc=self.ahora) for m in det["modelos"]}
                    rut = [o for o in self.obs.get(k, []) if o.report_type != "SPECI" and o.value_tenths is not None]
                    if rut:
                        ult = max(rut, key=lambda o: o.obs_time_utc)
                        if (self.ahora - ult.obs_time_utc).total_seconds() < 3 * 3600:
                            t_obs = ult.value_tenths / 10.0
                            val_a = {m: weather.valor_det(det, m, ult.obs_time_utc) for m in det["modelos"]}
                try:
                    pred = model.predecir_v1(e.tipo, e.brackets, st["tz"], e.fecha, self.ahora, ext_det, self.calib.get(k),
                                             st.get("escala", "tenths"), ens_sd, obs_dec, ext_r, val_a, t_obs)
                    version = MODEL_VERSION
                except Exception as ex:  # noqa: BLE001
                    self.aviso(f"v1 {k} {e.fecha}: {type(ex).__name__}: {ex}")
                    pred = None
            if pred is None and ext_dia:
                version = MODEL_VERSION_RESPALDO
                pred = model.predecir(e.tipo, e.brackets, st["tz"], e.fecha, self.ahora, ext_dia, ext_resto,
                                      obs_dec, self.calib.get(k), st.get("escala", "tenths"), err)
            if pred is None:
                sin_datos += 1
                continue
            snap = {
                "ts": iso(self.ahora), "plazo": pred.plazo, "q": [r4(x) for x in pred.probs],
                "mercado": [None] * len(e.mercados), "bid": [None] * len(e.mercados), "ask": [None] * len(e.mercados),
                "obs": pred.observado, "media": r4(pred.media_c), "sd": r4(pred.sd_c),
                "p10": r4(pred.p10), "p50": r4(pred.p50), "p90": r4(pred.p90),
                "sesgo": r4(pred.sesgo_c), "rmse": r4(pred.rmse_c), "modelos": pred.modelos,
                "miembros": pred.n_miembros, "error_actual": r4(err), "version": version,
            }
            self.predicciones[e.id] = {"evento": e, "pred": pred, "snap": snap, "fin": fin, "inicio": inicio, "version": version,
                                       "picos": ex.get("descartados") or [], "valor_con_picos": ex.get("valor_con_picos"),
                                       "valor_sin_picos": ex.get("valor")}
            hechas += 1
            v1n += version == MODEL_VERSION
        return {"predicciones": hechas, "con_v1": v1n, "sin_pronostico": sin_datos}

    def _mercado(self, e: polymarket.Evento) -> dict:
        """Precio mostrado (libro actual; si no hay libro, el último precio de Gamma)."""
        mostrado, bid, ask = [], [], []
        for m in e.mercados:
            lb = self.libros.get(m.token_yes or "")
            mostrado.append(r4(lb.mostrado() if lb and lb.mostrado() is not None else m.precio_yes))
            bid.append(r4(lb.best_bid) if lb else None)
            ask.append(r4(lb.best_ask) if lb else None)
        return {"mercado": mostrado, "bid": bid, "ask": ask}

    # ---------------------------------------------------------------- 8. señales y papel
    def segmentos(self) -> dict:
        """Desempeño acumulado del modelo frente al mercado por tipo de registro."""
        from .scoring import estadisticas_segmento
        return {s: estadisticas_segmento(self.eventos_reg, s) for s in ("pred_vispera", "pred_mediodia")}

    def senales_y_papel(self):
        """Entradas según las reglas de producción (estrategia.py), iguales a las de la simulación.

        Solo se registran en papel si las reglas pasaron la simulación fuera de muestra (self.aprobacion).
        """
        est = self.est
        self.seg_stats = self.segmentos()
        fee = evm.FeeModel(self.p.fee_rate)
        candidatas, cerca = [], []
        for eid, d in self.predicciones.items():
            e, pred, fin = d["evento"], d["pred"], d["fin"]
            st = self.estaciones[e.icao]
            local = self.ahora.astimezone(ZoneInfo(st["tz"]))
            if not estm.en_ventana(e.tipo, pred.plazo, local.hour + local.minute / 60, est):
                continue
            # Precios del mercado para la regla: punto medio del libro (como el historial de la simulación). El
            # «precio mostrado» usa el último negociado cuando el spread es ancho, que puede ser viejo y descuadraba
            # ~40 % de los eventos; solo se usa en intervalos sin libro de ambos lados.
            mostrados = d["snap"].get("mercado") or []
            precios = []
            for i, m in enumerate(e.mercados):
                lb = self.libros.get(m.token_yes or "")
                if lb is not None and lb.best_bid is not None and lb.best_ask is not None:
                    precios.append((lb.best_bid + lb.best_ask) / 2)
                else:
                    precios.append(mostrados[i] if i < len(mostrados) else None)
            d["precios_regla"] = [r4(x) if x is not None else None for x in precios]
            if not estm.coherente(precios, est):
                continue
            horas = (fin - self.ahora).total_seconds() / 3600
            picos_cambian = d.get("valor_con_picos") is not None and d.get("valor_con_picos") != d.get("valor_sin_picos")
            c1 = (((self.calib.get(e.icao) or {}).get("v1") or {}).get(e.tipo) or {}).get("blend") or {}
            calibrada = (c1.get("n1") or 0) >= self.p.min_dias_calibracion
            qb = estm.mezclar(pred.probs, precios, est.peso_modelo)
            d["q_mezcla"] = [r4(x) for x in qb]
            filas = []
            for i, m in enumerate(e.mercados):
                lb = self.libros.get(m.token_yes or "")
                if lb is None or m.closed:
                    continue
                for lado in est.lados:
                    qq = float(qb[i]) if lado == "YES" else 1.0 - float(qb[i])
                    if lado == "YES":
                        asks, best_bid = lb.asks[:20], lb.best_bid
                    else:
                        asks = evm.no_asks_from_yes_bids(lb.bids[:20])
                        best_bid = None if lb.best_ask is None else round(1.0 - lb.best_ask, 6)
                    qb_ = estm.q_bajo(qq, est)
                    ev_ = evm.evaluate(qq, asks, best_bid, self.p.stake_usd, fee, q_low=qb_, side=lado)
                    if not np.isfinite(ev_.ev_net):
                        continue
                    mid_lado = float(precios[i]) if lado == "YES" else 1.0 - float(precios[i])
                    entra, _ = estm.decide(qq, mid_lado, ev_.fill.avg_price, ev_.fee_per_share, ev_.spread, est)
                    bloqueo = ("dato METAR sospechoso" if picos_cambian else "estación sin calibrar" if not calibrada
                               else "no hay $10 disponibles en el libro" if not ev_.fill.complete else None)
                    if not entra or bloqueo:
                        # lo más cerca de cumplir la regla: cuánto falta por acción (solo informativo)
                        if est.precio_min <= mid_lado <= est.precio_max and (ev_.spread is None or ev_.spread <= est.max_spread):
                            costo = ev_.fill.avg_price + ev_.fee_per_share
                            falta = max(est.ev_min - ev_.ev_net, costo - qb_, 0.0)
                            cerca.append({"ciudad": e.ciudad, "icao": e.icao, "label": m.label, "lado": lado,
                                          "precio": r4(ev_.fill.avg_price), "q": r4(qq), "q_modelo": r4(float(pred.probs[i]) if lado == "YES" else 1.0 - float(pred.probs[i])),
                                          "p_mercado": r4(mid_lado), "falta": round(falta, 4), "bloqueo": bloqueo if entra else None,
                                          "hora_local": local.strftime("%H:%M")})
                        continue
                    q_mod = float(pred.probs[i]) if lado == "YES" else 1.0 - float(pred.probs[i])
                    fila = {
                        "evento": eid, "mercado": m.id, "label": m.label, "lado": lado, "q": r4(qq), "q_bajo": r4(qb_),
                        "q_modelo": r4(q_mod), "precio": r4(ev_.fill.avg_price), "mejor_ask": r4(ev_.best_ask),
                        "mejor_bid": r4(ev_.best_bid), "spread": r4(ev_.spread), "comision": r4(ev_.fee_per_share),
                        "ev_neto": r4(ev_.ev_net), "ev_neto_bajo": r4(ev_.ev_net_low), "dif_prob": r4(ev_.diff_prob),
                        "kelly": r4(ev_.kelly), "profundidad_usd": round(evm.depth_within(asks, 0.02), 1),
                        "horas_al_cierre": round(horas, 2), "nivel": "candidata", "plazo": pred.plazo,
                        "razones": [f"regla {est.nombre} {est.version} ({self.aprobacion.get('estado')}): ganancia esperada {ev_.ev_net:+.3f} por acción"],
                        "puntaje": round(ev_.ev_net * ev_.fill.shares, 3), "acciones": r4(ev_.fill.shares),
                        "completo": ev_.fill.complete, "ambiguedad": 0.0, "p_mercado": r4(mid_lado),
                        "ganancia_esperada_usd": round(ev_.ev_net * ev_.fill.shares, 2),
                        "precio_max": estm.precio_max_entrada(qq, self.p.fee_rate, est), "guardia": None,
                    }
                    filas.append(fila)
                    candidatas.append((fila["puntaje"], fila, e, ev_, asks))
            d["evaluaciones"] = filas
        cerca.sort(key=lambda x: x["falta"])
        self.cerca = cerca[:8]
        if not self.aprobacion.get("opera"):
            candidatas = []  # regla descartada o sin evaluar: ni en «Ahora» ni en papel
        self.senales = [c[1] for c in candidatas]
        abiertas = self._abrir(candidatas)
        try:
            self.resumen_ordenes = self._ordenes(candidatas)
        except Exception as ex:  # noqa: BLE001 — la estrategia pasiva no debe tumbar la de compra inmediata
            self.aviso(f"órdenes límite: {type(ex).__name__}: {ex}")
            self.resumen_ordenes = {}
        vistas = leer_json(DATA / "estado" / "senales.json", {}) or {}
        for _, f, *_ in candidatas:
            k = f"{f['mercado']}:{f['lado']}"
            v = vistas.get(k) or {"primera": iso(self.ahora), "precio_inicial": f["precio"]}
            v["ultima"] = iso(self.ahora)
            vistas[k] = v
            f["primera_vez"] = v["primera"]
        limite = iso(self.ahora - timedelta(days=5))
        self.senales_vistas = {k: v for k, v in vistas.items() if v.get("ultima", "") >= limite}
        escribir_json(DATA / "estado" / "senales.json", self.senales_vistas)
        self.senales.sort(key=lambda f: -f["puntaje"])
        return {"candidatas": len(candidatas), "papel_abiertas_nuevas": abiertas, "ordenes": self.resumen_ordenes,
                "regla": self.aprobacion.get("estado")}

    def caja(self, pasiva: bool = False) -> float:
        """Capital simulado libre: inicial + resultados liquidados − costo de lo abierto (− órdenes pendientes)."""
        lista = self.papel_pasivo if pasiva else self.papel
        liq = sum(t.get("pnl") or 0.0 for t in lista if t["estado"] in ("cerrada", "provisional"))
        abierto = sum(t["costo_total"] for t in lista if t["estado"] == "abierta")
        reservado = sum(o["precio"] * o["acciones"] for o in self.ordenes if o["estado"] == "pendiente") if pasiva else 0.0
        return self.p.capital_inicial + liq - abierto - reservado

    def _abrir(self, candidatas) -> int:
        abiertas = [t for t in self.papel if t["estado"] == "abierta"]
        registradas = {(t["mercado"], t["lado"]): t for t in self.papel if t["estado"] == "abierta"}
        claves = set(registradas)
        por_evento: dict[str, int] = {}
        for t in abiertas:
            por_evento[t["evento"]] = por_evento.get(t["evento"], 0) + 1
        caja = self.caja()
        self.registro_senal: dict[tuple, dict] = {}
        nuevas = 0
        for score, f, e, ev_, asks in sorted(candidatas, key=lambda x: -x[0]):
            clave = (f["mercado"], f["lado"])
            if clave in claves:
                t0 = registradas.get(clave)
                self.registro_senal[clave] = {"estado": "registrada", "id": t0["id"] if t0 else None,
                                              "precio": t0["precio_medio"] if t0 else None,
                                              "abierta": t0["abierta"] if t0 else None}
                continue
            if len(abiertas) + nuevas >= self.p.max_abiertas or por_evento.get(e.id, 0) >= self.p.max_por_evento:
                self.registro_senal[clave] = {"estado": "limite"}
                continue
            if not ev_.fill.complete or ev_.fill.shares <= 0:
                self.registro_senal[clave] = {"estado": "sin_liquidez"}
                continue
            costo = ev_.fill.shares * (ev_.fill.avg_price + ev_.fee_per_share)
            if costo > caja:
                self.registro_senal[clave] = {"estado": "sin_capital"}
                continue
            caja -= costo
            t = {
                "id": f"{self.ahora.strftime('%Y%m%d%H%M')}-{f['mercado']}-{f['lado']}",
                "abierta": iso(self.ahora), "evento": e.id, "mercado": f["mercado"], "label": f["label"],
                "lado": f["lado"], "ciudad": e.ciudad, "icao": e.icao, "fecha": e.fecha.isoformat(),
                "tipo": e.tipo, "unidad": e.unidad, "titulo": e.titulo,
                "stake": self.p.stake_usd, "acciones": round(ev_.fill.shares, 4),
                "precio_medio": round(ev_.fill.avg_price, 4), "comision_por_accion": round(ev_.fee_per_share, 5),
                "costo_total": round(costo, 4), "q": f["q"], "q_bajo": f["q_bajo"], "ev_neto": f["ev_neto"],
                "ev_neto_bajo": f["ev_neto_bajo"], "ev_total_usd": round(f["ev_neto"] * ev_.fill.shares, 3),
                "kelly": f["kelly"], "nivel": f["nivel"], "razones": f["razones"], "mejor_bid": f["mejor_bid"],
                "mejor_ask": f["mejor_ask"], "spread": f["spread"], "profundidad_usd": f["profundidad_usd"],
                "horas_al_cierre": f["horas_al_cierre"], "plazo": f["plazo"], "modelo": self.predicciones[e.id].get("version", MODEL_VERSION),
                "libro_usado": [[round(p, 4), round(s, 2)] for p, s in asks[: ev_.fill.levels_used]],
                "estado": "abierta",
            }
            self.papel.append(t)
            self.registro_senal[clave] = {"estado": "registrada", "id": t["id"], "precio": t["precio_medio"],
                                          "abierta": t["abierta"], "nueva": True}
            claves.add((f["mercado"], f["lado"]))
            por_evento[e.id] = por_evento.get(e.id, 0) + 1
            nuevas += 1
        return nuevas

    # ---------------------------------------------------------------- 8a. órdenes límite simuladas
    def _lado_libro(self, lb, lado: str):
        """(mejor bid, mejor ask) del lado YES o NO a partir del libro del YES."""
        if lado == "YES":
            return lb.best_bid, lb.best_ask
        return (None if lb.best_ask is None else round(1 - lb.best_ask, 4)), (None if lb.best_bid is None else round(1 - lb.best_bid, 4))

    def _ordenes(self, candidatas) -> dict:
        """Estrategia pasiva: oferta de compra al mejor bid (+1 tick si cabe), sin comisión de maker.

        Se llena solo si en un ciclo posterior el ask del mismo lado baja a ese precio o menos (si alguien
        ofrece vender ahí, la oferta en reposo habría casado antes). Se cancela si la señal se debilita y
        vence al terminar el día del evento. Es conservador: no ve lo que pasa entre ciclos.
        """
        token_de = {mk["id"]: mk.get("yes") for r in self.eventos_reg.values() for mk in r.get("mercados", [])}
        qmez = {}  # probabilidad de la regla (mezcla modelo-mercado) para cada mercado y lado dentro de la ventana
        for d in self.predicciones.values():
            for i, m in enumerate(d["evento"].mercados):
                if d.get("q_mezcla") and d["q_mezcla"][i] is not None:
                    qmez[(m.id, "YES")] = d["q_mezcla"][i]
                    qmez[(m.id, "NO")] = 1.0 - d["q_mezcla"][i]
        fins = {eid: d["fin"] for eid, d in self.predicciones.items()}
        llenadas = canceladas = nuevas = 0
        # 1) órdenes pendientes
        for o in self.ordenes:
            if o["estado"] != "pendiente":
                continue
            lb = self.libros.get(token_de.get(o["mercado"]) or "")
            vence = parse_iso(o["vence"]) if o.get("vence") else fins.get(o["evento"])
            if vence is None or self.ahora >= vence:
                o.update({"estado": "vencida", "cerrada": iso(self.ahora), "motivo": "terminó el día del evento sin llenarse"})
                canceladas += 1
                continue
            if lb is not None:
                _, ask = self._lado_libro(lb, o["lado"])
                if ask is not None and ask <= o["precio"] + 1e-9:
                    o.update({"estado": "llenada", "llenada": iso(self.ahora)})
                    t = {k: o[k] for k in ("evento", "mercado", "label", "lado", "ciudad", "icao", "fecha", "tipo", "unidad", "titulo",
                                           "q", "q_bajo", "plazo", "modelo")}
                    t.update({"id": f"P-{o['id']}", "estrategia": "pasiva", "abierta": iso(self.ahora), "orden_creada": o["creada"],
                              "stake": round(o["precio"] * o["acciones"], 4), "acciones": o["acciones"], "precio_medio": o["precio"],
                              "comision_por_accion": 0.0, "costo_total": round(o["precio"] * o["acciones"], 4),
                              "ev_neto": round(o["q"] - o["precio"], 4), "ev_total_usd": round((o["q"] - o["precio"]) * o["acciones"], 3),
                              "estado": "abierta"})
                    self.papel_pasivo.append(t)
                    llenadas += 1
                    continue
            if o["evento"] not in self.predicciones:
                continue  # sin predicción en este ciclo: se mantiene hasta el próximo
            qq = qmez.get((o["mercado"], o["lado"]))
            motivo = None
            if qq is None:
                motivo = "el mercado salió de la ventana de la regla"
            elif qq - o["precio"] < self.est.ev_min or estm.q_bajo(qq, self.est) <= o["precio"]:
                motivo = f"la señal se debilitó (probabilidad {qq:.2f} frente a la oferta de {o['precio']:.3f})"
            if motivo:
                o.update({"estado": "cancelada", "cerrada": iso(self.ahora), "motivo": motivo})
                canceladas += 1
        # 2) órdenes nuevas para señales candidatas sin orden ni posición pasiva
        ocupadas = {(o["mercado"], o["lado"]) for o in self.ordenes if o["estado"] == "pendiente"}
        ocupadas |= {(t["mercado"], t["lado"]) for t in self.papel_pasivo if t["estado"] == "abierta"}
        caja = self.caja(pasiva=True)
        for score, f, e, ev_, asks in sorted(candidatas, key=lambda x: -x[0]):
            clave = (f["mercado"], f["lado"])
            pmax_maker = estm.precio_max_entrada(f["q"], 0.0, self.est, maker=True)
            if clave in ocupadas or pmax_maker is None:
                continue
            lb = self.libros.get(token_de.get(f["mercado"]) or "")
            if lb is None:
                continue
            bid, ask = self._lado_libro(lb, f["lado"])
            if bid is None or ask is None:
                continue
            tick = lb.tick if lb.tick else (0.001 if bid < 0.04 or bid > 0.96 else 0.01)
            precio = round(bid + tick, 3) if bid + tick < ask - 1e-9 else bid
            precio = min(precio, pmax_maker)
            if precio <= 0 or precio >= ask:
                continue
            acciones = round(self.p.stake_usd / precio, 2)
            if precio * acciones > caja:
                continue
            caja -= precio * acciones
            self.ordenes.append({
                "id": f"{self.ahora.strftime('%Y%m%d%H%M')}-{f['mercado']}-{f['lado']}", "creada": iso(self.ahora),
                "estado": "pendiente", "evento": e.id, "mercado": f["mercado"], "label": f["label"], "lado": f["lado"],
                "ciudad": e.ciudad, "icao": e.icao, "fecha": e.fecha.isoformat(), "tipo": e.tipo, "unidad": e.unidad,
                "titulo": e.titulo, "precio": precio, "acciones": acciones, "q": f["q"], "q_bajo": f["q_bajo"],
                "precio_max": pmax_maker, "mejor_bid": bid, "mejor_ask": ask, "plazo": f["plazo"],
                "modelo": self.predicciones[e.id].get("version", MODEL_VERSION),
                "vence": iso(self.predicciones[e.id]["fin"]),
            })
            ocupadas.add(clave)
            nuevas += 1
        # recorte del historial de órdenes cerradas (más de 10 días)
        limite = iso(self.ahora - timedelta(days=10))
        self.ordenes = [o for o in self.ordenes if o["estado"] == "pendiente" or (o.get("cerrada") or o.get("llenada") or "") >= limite]
        for o in self.ordenes:  # la más reciente de cada mercado y lado manda
            self.registro_orden[(o["mercado"], o["lado"])] = {k: o.get(k) for k in ("estado", "precio", "creada", "llenada", "cerrada", "motivo")}
        return {"nuevas": nuevas, "llenadas": llenadas, "canceladas": canceladas,
                "pendientes": sum(o["estado"] == "pendiente" for o in self.ordenes)}

    # ---------------------------------------------------------------- 8b. capital
    def capital(self):
        """Marca a mercado las operaciones abiertas y agrega un punto a la serie de capital."""
        token_de = {}
        for r in self.eventos_reg.values():
            for mk in r.get("mercados", []):
                token_de[mk["id"]] = mk.get("yes")
        def estado(lista, pasiva):
            valor = 0.0
            for t in lista:
                if t["estado"] != "abierta":
                    continue
                lb = self.libros.get(token_de.get(t["mercado"]) or "")
                marca = None
                if lb is not None and lb.mid is not None:
                    # precio medio del mercado (marcar al bid restaría el spread a cada entrada recién abierta)
                    marca = round(lb.mid if t["lado"] == "YES" else 1.0 - lb.mid, 4)
                if marca is not None:
                    t["marca"], t["marca_ts"] = marca, iso(self.ahora)
                valor += t["acciones"] * (t.get("marca") if t.get("marca") is not None else t["precio_medio"])
            abiertas = [t for t in lista if t["estado"] == "abierta"]
            liq = [t for t in lista if t["estado"] in ("cerrada", "provisional")]
            reservado = sum(o["precio"] * o["acciones"] for o in self.ordenes if o["estado"] == "pendiente") if pasiva else 0.0
            caja = self.caja(pasiva)
            return {"caja": round(caja, 2), "costo_abierto": round(sum(t["costo_total"] for t in abiertas), 2),
                    "valor_abierto": round(valor, 2), "pnl_realizado": round(sum(t["pnl"] for t in liq), 2),
                    "capital": round(caja + valor + reservado, 2), "reservado": round(reservado, 2),
                    "n_abiertas": len(abiertas), "n_liquidadas": len(liq)}

        punto = {"ts": iso(self.ahora), **estado(self.papel, False), "pasiva": estado(self.papel_pasivo, True)}
        agregar_jsonl(DATA / "estado" / "capital.jsonl", [punto])
        self.punto_capital = punto
        return {"capital": punto["capital"], "caja": punto["caja"], "abiertas": punto["n_abiertas"]}

    # ---------------------------------------------------------------- 9. resolución
    def resolver(self):
        """Resultados, del más rápido al definitivo.

        1. Durante el día: si lo observado ya decide una posición (la máxima ya superó el intervalo, etc.).
        2. Al terminar el día local: resultado con los METAR del día completo (provisional).
        3. Resultado oficial de Polymarket: se consulta en cada ciclo desde que termina el día (Polymarket
           resuelve solo, en general en menos de una hora).
        """
        metar_ok, oficiales, parciales = 0, 0, 0
        por_consultar = []
        con_pos = {t["evento"] for t in self.papel + self.papel_pasivo if t["estado"] in ("abierta", "provisional")}
        for eid, r in self.eventos_reg.items():
            k = r.get("icao")
            st = self.estaciones.get(k)
            if not st:
                continue
            dia = date.fromisoformat(r["fecha"])
            zona = ZoneInfo(st["tz"])
            inicio = datetime(dia.year, dia.month, dia.day, tzinfo=zona)
            fin = inicio + timedelta(days=1)
            if eid in con_pos and self.ahora >= inicio and not r.get("resultado_oficial") and k in self.obs:
                dec = obs.extremo_confirmado(self.obs[k], st["tz"], dia, r["unidad"], r["tipo"], hasta=min(self.ahora, fin))
                if dec:
                    r["decision_parcial"] = {**dec, "calculado": iso(self.ahora)}
                    parciales += 1
            if self.ahora < fin:
                continue
            if not r.get("resultado_metar") or not r["resultado_metar"].get("final"):
                ex = obs.extremo_del_dia(self.obs.get(k, []), st["tz"], dia, r["unidad"], r["tipo"])
                if ex["valor"] is not None:
                    try:
                        brs = [parse_bracket(x) for x in r["labels"]]
                        idx = bracket_index(brs, ex["valor"])
                        ex["label"] = r["labels"][idx]
                    except ValueError:
                        ex["label"] = None
                    ex["final"] = bool(ex["completo"] and self.ahora >= fin + timedelta(hours=6))
                    ex["calculado"] = iso(self.ahora)
                    r["resultado_metar"] = ex
                    metar_ok += 1
            if not r.get("resultado_oficial"):
                por_consultar.append(eid)
        if por_consultar and self.polymarket_ok is not False:
            try:
                crudos = polymarket.eventos_por_id(self.http, por_consultar[:80])
            except HttpError as e:
                crudos = {}
                self.aviso(f"resolución oficial: {e}")
            for eid, raw in crudos.items():
                res = polymarket.resultado_oficial(raw)
                if res:
                    res["detectado"] = iso(self.ahora)
                    self.eventos_reg[eid]["resultado_oficial"] = res
                    oficiales += 1
        liquidadas = self._liquidar()
        return {"metar": metar_ok, "oficiales_nuevos": oficiales, "decisiones_parciales": parciales,
                "operaciones_liquidadas": liquidadas}

    def _liquidar(self) -> int:
        """Marca cada posición con el mejor resultado disponible; devuelve cuántas cambiaron en este ciclo."""
        n = 0
        for t in self.papel + self.papel_pasivo:
            if t["estado"] not in ("abierta", "provisional"):
                continue
            r = self.eventos_reg.get(t["evento"])
            if not r:
                continue
            ofi, met, dec = r.get("resultado_oficial"), r.get("resultado_metar"), r.get("decision_parcial")
            ganador, decision, si = None, None, None
            if ofi:
                ganador, fuente, final = ofi["label"], "polymarket", True
            elif (met and met.get("label") and met.get("completo")
                  and met.get("valor_con_picos") in (None, met.get("valor"))):
                ganador, fuente, final = met["label"], "metar", False
            elif dec and (si := obs.decide_si(t["label"], r["tipo"], dec["valor"])) is not None:
                fuente, final = "metar_parcial", False
                decision = (f"{'la máxima ya llegó a' if r['tipo'] == 'max' else 'la mínima ya bajó a'} "
                            f"{dec['valor']}°{r['unidad']} ({dec['hora_local']} hora local)")
            else:
                continue
            gana = (((t["label"] == ganador) if ganador is not None else si) == (t["lado"] == "YES"))
            pago = t["acciones"] if gana else 0.0
            estado = "cerrada" if final else "provisional"
            if (t["estado"], t.get("fuente_resultado"), t.get("acerto")) != (estado, fuente, gana):
                if t.get("acerto") is not None and t["acerto"] != gana:
                    t["corregida"] = True  # p. ej., el resultado oficial no coincidió con los METAR
                t["cerrada"] = iso(self.ahora)  # último cambio de resultado
                n += 1
            t.setdefault("resuelta", iso(self.ahora))  # primera vez que se supo el resultado
            t.update({"resultado_label": ganador, "fuente_resultado": fuente, "acerto": gana, "decision": decision,
                      "pago": round(pago, 4), "pnl": round(pago - t["costo_total"], 4), "estado": estado})
            if ofi:
                t["oficial"] = ofi.get("cerrado") or ofi.get("detectado")
        return n

    # ---------------------------------------------------------------- 10. puntajes y archivo
    def puntuar(self):
        from .scoring import puntuar_evento
        n = 0
        for r in self.eventos_reg.values():
            if puntuar_evento(r):
                n += 1
        # archivo: eventos resueltos hace más de 10 días salen del estado activo
        viejos = []
        for eid, r in list(self.eventos_reg.items()):
            if r.get("resultado_oficial") and date.fromisoformat(r["fecha"]) < self.ahora.date() - timedelta(days=10):
                viejos.append(r)
                del self.eventos_reg[eid]
            elif (not r.get("resultado_oficial") and date.fromisoformat(r["fecha"]) < self.ahora.date() - timedelta(days=20)):
                r["sin_resolucion_oficial"] = True
                viejos.append(r)
                del self.eventos_reg[eid]
        if viejos:
            agregar_jsonl(DATA / "historial" / f"eventos-{self.ahora.strftime('%Y-%m')}.jsonl", viejos)
        return {"puntuados_nuevos": n, "archivados": len(viejos)}

    # ---------------------------------------------------------------- ejecución
    def guardar(self):
        escribir_json(DATA / "estado" / "eventos.json", self.eventos_reg)
        escribir_json(DATA / "estado" / "estaciones.json", self.estaciones, indent=1)
        escribir_json(DATA / "estado" / "calibracion.json", self.calib, indent=1)
        escribir_json(DATA / "estado" / "papel.json", self.papel, indent=1)
        escribir_json(DATA / "estado" / "ordenes.json", self.ordenes, indent=1)
        escribir_json(DATA / "estado" / "papel_pasivo.json", self.papel_pasivo, indent=1)

    def ejecutar(self) -> dict:
        self.etapa("eventos", self.cargar_eventos)
        if not self.eventos_vivos:
            # sin Polymarket se siguen registrando observaciones de eventos conocidos
            self.modeladas = []
            self.necesitan_metar = sorted({r["icao"] for r in self.eventos_reg.values()
                                           if r.get("icao") in self.estaciones and not r.get("resultado_oficial")})
            self.etapa("metar", self.actualizar_metar)
        else:
            self.etapa("estaciones", self.preparar_estaciones)
            self.etapa("metar", self.actualizar_metar)
            self.etapa("pronosticos", self.actualizar_pronosticos)
            self.etapa("deterministas", self.actualizar_deterministas)
            self.etapa("calibracion", self.calibrar)
            self.etapa("predicciones", self.predecir)
            self.etapa("libros", self.cargar_libros)
            self.etapa("senales", self.senales_y_papel)
        self.etapa("resolucion", self.resolver)
        self.etapa("capital", self.capital)
        self.etapa("puntajes", self.puntuar)
        self.salud["fuentes"] = self.http.resumen()
        self.salud["polymarket_accesible"] = self.polymarket_ok
        self.salud["duracion_s"] = round(time.monotonic() - self.t0, 1)
        self.guardar()
        from .site import construir
        self.etapa("tablero", lambda: construir(self))
        salud_hist = leer_json(DATA / "estado" / "salud.json", []) or []
        salud_hist = (salud_hist + [self.salud])[-96:]
        escribir_json(DATA / "estado" / "salud.json", salud_hist)
        return self.salud
