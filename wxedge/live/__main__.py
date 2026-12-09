"""Uso:
    python -m wxedge.live ciclo      # un ciclo completo (lo que corre cada 15 minutos)
    python -m wxedge.live sondeo     # prueba cada fuente y guarda muestras en data/muestras/
    python -m wxedge.live backtest [--dias 60] [--hasta AAAA-MM-DD] [--solo-simular] [--presupuesto-min 230]
                                     # simulación con eventos ya resueltos (ver backtest.py)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone


def sondeo() -> int:
    from .config import AWC, CLOB, DATA, GAMMA, OM_ENSEMBLE, TAG_DAILY_TEMPERATURE
    from .http import Http
    from .store import escribir_json

    http = Http(timeout=20, retries=1)
    out = {"ts": datetime.now(timezone.utc).isoformat()}
    pruebas = {
        "gamma": lambda: http.get(f"{GAMMA}/events", params={"tag_id": TAG_DAILY_TEMPERATURE, "closed": "false", "limit": 2,
                                                             "order": "endDate", "ascending": "false"}),
        "awc": lambda: http.get(f"{AWC}/metar", params={"ids": "KLGA", "format": "raw", "hours": 2}, expect="text"),
        "openmeteo": lambda: http.get(OM_ENSEMBLE, params={"latitude": 40.78, "longitude": -73.88, "hourly": "temperature_2m",
                                                           "models": "gfs025", "forecast_days": 1}),
    }
    for k, fn in pruebas.items():
        try:
            res = fn()
            out[k] = "ok"
            escribir_json(DATA / "muestras" / f"{k}.json", res if not isinstance(res, str) else {"texto": res[:5000]}, indent=1)
            if k == "gamma" and res:
                ev = res[0]
                mk = (ev.get("markets") or [{}])[0]
                tok = json.loads(mk.get("clobTokenIds") or "[]")
                if tok:
                    book = http.get(f"{CLOB}/book", params={"token_id": tok[0]})
                    escribir_json(DATA / "muestras" / "clob_book.json", book, indent=1)
                    books = http.post(f"{CLOB}/books", json=[{"token_id": t} for t in tok])
                    escribir_json(DATA / "muestras" / "clob_books.json", books, indent=1)
                    out["clob"] = "ok"
        except Exception as e:  # noqa: BLE001
            out[k] = f"error: {e}"
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "ciclo"
    if cmd == "sondeo":
        return sondeo()
    if cmd == "ciclo":
        from .pipeline import Ciclo
        salud = Ciclo().ejecutar()
        resumen = {k: v for k, v in salud.items() if k not in ("errores",)}
        print(json.dumps(resumen, ensure_ascii=False, indent=1, default=str))
        for e in salud.get("errores", []):
            print(f"\n[ERROR en {e['etapa']}] {e['error']}\n{e.get('traza', '')}", file=sys.stderr)
        return 0
    if cmd == "backtest":
        import argparse
        from datetime import date

        from .backtest import ejecutar
        ap = argparse.ArgumentParser(prog="wxedge.live backtest")
        ap.add_argument("--dias", type=int, default=60)
        ap.add_argument("--hasta", type=date.fromisoformat, default=None)
        ap.add_argument("--solo-simular", action="store_true")
        ap.add_argument("--presupuesto-min", type=float, default=230.0)
        ap.add_argument("--tipos", default="max", help="max, min o max,min")
        a = ap.parse_args(argv[2:])
        res = ejecutar(dias=a.dias, hasta=a.hasta, solo_simular=a.solo_simular, presupuesto_min=a.presupuesto_min,
                       tipos=tuple(x.strip() for x in a.tipos.split(",") if x.strip()))
        print(json.dumps({k: res[k] for k in ("cobertura", "veredicto", "duracion_min", "n_errores")}, ensure_ascii=False, indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
