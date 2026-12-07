"""Cliente HTTP con reintentos, límites de tiempo y estadística por servicio."""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from urllib.parse import urlparse

import requests

from .config import USER_AGENT


class HttpError(RuntimeError):
    pass


class Http:
    def __init__(self, timeout: float = 25.0, retries: int = 3):
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.stats = defaultdict(lambda: {"ok": 0, "error": 0, "ms": 0.0, "ultimo_error": None})
        self._lock = threading.Lock()
        self._host_wait: dict[str, float] = {}

    def _record(self, host: str, ok: bool, ms: float, err: str | None = None):
        with self._lock:
            s = self.stats[host]
            s["ok" if ok else "error"] += 1
            s["ms"] += ms
            if err:
                s["ultimo_error"] = err[:300]

    def pace(self, host: str, min_interval_s: float):
        """Espera para no superar una frecuencia por servicio (IEM limita por IP)."""
        with self._lock:
            now = time.monotonic()
            nxt = self._host_wait.get(host, 0.0)
            wait = max(0.0, nxt - now)
            self._host_wait[host] = max(now, nxt) + min_interval_s
        if wait:
            time.sleep(wait)

    def request(self, method: str, url: str, *, params=None, json=None, expect: str = "json",
                retries: int | None = None, timeout: float | None = None):
        host = urlparse(url).netloc
        retries = self.retries if retries is None else retries
        last = None
        for attempt in range(retries + 1):
            t0 = time.monotonic()
            try:
                r = self.session.request(method, url, params=params, json=json,
                                         timeout=timeout or self.timeout)
                ms = (time.monotonic() - t0) * 1000
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}"
                    self._record(host, False, ms, f"{last} {r.text[:120]}")
                    if attempt < retries:
                        time.sleep(min(20, 2 ** (attempt + 1)))
                        continue
                    raise HttpError(f"{host}: {last}")
                if r.status_code >= 400:
                    self._record(host, False, ms, f"HTTP {r.status_code} {r.text[:200]}")
                    raise HttpError(f"{host}: HTTP {r.status_code}: {r.text[:200]}")
                self._record(host, True, ms)
                if expect == "json":
                    return r.json()
                return r.text
            except (requests.ConnectionError, requests.Timeout) as e:
                ms = (time.monotonic() - t0) * 1000
                last = f"{type(e).__name__}: {e}"
                self._record(host, False, ms, last)
                if attempt < retries:
                    time.sleep(min(20, 2 ** (attempt + 1)))
                    continue
                raise HttpError(f"{host}: {last}") from e
        raise HttpError(f"{host}: {last}")

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def post(self, url, **kw):
        return self.request("POST", url, **kw)

    def resumen(self) -> dict:
        out = {}
        for host, s in self.stats.items():
            n = s["ok"] + s["error"]
            out[host] = {"ok": s["ok"], "error": s["error"],
                         "ms_promedio": round(s["ms"] / n, 1) if n else None,
                         "ultimo_error": s["ultimo_error"]}
        return out
