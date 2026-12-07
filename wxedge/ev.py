"""Motor de valor esperado para contratos binarios que pagan 1 USD si ocurren.

Para una acción YES comprada a precio p con probabilidad estimada q:

    EV = q(1 - p) - (1 - q)p = q - p        (USD por acción)
    ROI = (q - p) / p                        (por USD invertido)

Con costos de ejecución, el precio efectivo es el precio medio de llenado más la comisión por
acción:  p_eff = p_fill + feeRate · p_fill · (1 - p_fill).  EV neto = q - p_eff.

El motor separa cinco cantidades que no deben confundirse:
  1. diferencia probabilística  q - p_mid (no es EV: nadie compra al punto medio)
  2. EV bruto                   q - best_ask
  3. EV neto                    q - p_eff (spread, deslizamiento y comisión)
  4. incertidumbre              EV neto con q_low (cota inferior de q)
  5. ventaja validada           si el segmento superó al mercado fuera de muestra (backtest)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

LEVELS = ("no_accionable", "vigilar", "candidata", "candidata_validada")


@dataclass(frozen=True)
class FeeModel:
    """Comisión taker de Polymarket: fee = C × feeRate × p × (1 - p). Los makers no pagan.

    0.01 es el coeficiente publicado para Weather desde el 20-nov-2026 (antes 0.05).
    Leer siempre el parámetro del propio mercado antes de operar.
    """

    fee_rate: float = 0.01

    def per_share(self, price: float) -> float:
        return self.fee_rate * price * (1.0 - price)


@dataclass
class Fill:
    shares: float
    cost: float
    avg_price: float
    levels_used: int
    complete: bool


def walk_book(asks: Sequence[tuple[float, float]], budget_usd: float | None = None,
              shares: float | None = None) -> Fill:
    """Recorre el libro (asks ascendentes) hasta gastar el presupuesto o llenar las acciones."""
    if (budget_usd is None) == (shares is None):
        raise ValueError("indicar budget_usd o shares")
    got, cost, used = 0.0, 0.0, 0
    for price, size in asks:
        if budget_usd is not None:
            room = budget_usd - cost
            if room <= 1e-9:
                break
            take = min(size, room / price)
        else:
            room = shares - got
            if room <= 1e-9:
                break
            take = min(size, room)
        got += take
        cost += take * price
        used += 1
    target_met = (budget_usd is not None and cost >= budget_usd - 1e-6) or (shares is not None and got >= shares - 1e-9)
    avg = cost / got if got > 0 else float("nan")
    return Fill(got, cost, avg, used, bool(target_met))


def no_asks_from_yes_bids(yes_bids: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """En un mercado binario, una oferta de compra YES a p equivale a una venta NO a 1 - p."""
    return sorted((round(1.0 - p, 6), s) for p, s in yes_bids)


def ev_per_share(q: float, p: float) -> float:
    return q - p


def roi(q: float, p: float) -> float:
    return (q - p) / p


def kelly_fraction(q: float, p_eff: float) -> float:
    """Fracción de Kelly para un binario comprado a p_eff: f* = (q - p_eff) / (1 - p_eff)."""
    if p_eff >= 1:
        return 0.0
    return max(0.0, (q - p_eff) / (1.0 - p_eff))


def beta_lower(q: float, n_eff: float, level: float = 0.90) -> float:
    """Cota inferior unilateral de q con una posterior Beta(q·n + 0.5, (1 - q)·n + 0.5)."""
    from scipy import stats

    a, b = q * n_eff + 0.5, (1 - q) * n_eff + 0.5
    return float(stats.beta.ppf(1 - level, a, b))


@dataclass
class CalibrationTable:
    """Frecuencias observadas por decil de probabilidad predicha (de la validación)."""

    edges: np.ndarray
    mean_pred: np.ndarray
    obs_freq: np.ndarray
    count: np.ndarray

    @classmethod
    def from_reliability(cls, df) -> "CalibrationTable":
        edges = np.concatenate([df["lo"].to_numpy(), [df["hi"].to_numpy()[-1]]])
        return cls(edges, df["mean_pred"].to_numpy(), df["obs_freq"].to_numpy(), df["count"].to_numpy())

    def conservative(self, q: float, z: float = 1.2816) -> tuple[float, float]:
        """q ajustado por el sesgo de su decil y cota inferior (por defecto, 90 % unilateral)."""
        i = int(np.clip(np.searchsorted(self.edges, q, side="right") - 1, 0, len(self.count) - 1))
        n = max(int(self.count[i]), 1)
        shrink = n / (n + 50.0)  # el sesgo estimado con pocos casos se encoge hacia 0
        q_adj = float(np.clip(q + shrink * (self.obs_freq[i] - self.mean_pred[i]), 1e-4, 1 - 1e-4))
        se = np.sqrt(q_adj * (1 - q_adj) / n)
        return q_adj, float(max(1e-4, q_adj - z * se))


@dataclass
class Evaluation:
    side: str
    q: float
    q_low: float
    best_bid: float | None
    best_ask: float | None
    mid: float | None
    spread: float | None
    fill: Fill
    fee_per_share: float
    diff_prob: float
    ev_gross: float
    ev_net: float
    ev_net_low: float
    roi_net: float
    kelly: float
    slippage: float
    cost_breakdown: dict = field(default_factory=dict)


def evaluate(q: float, asks: Sequence[tuple[float, float]], best_bid: float | None, stake_usd: float,
             fee: FeeModel = FeeModel(), q_low: float | None = None, side: str = "YES") -> Evaluation:
    """Evalúa comprar `side` con probabilidad q usando el libro de ventas `asks` de ese lado."""
    q_low = q if q_low is None else q_low
    best_ask = asks[0][0] if asks else None
    mid = (best_bid + best_ask) / 2 if (best_bid is not None and best_ask is not None) else None
    fill = walk_book(asks, budget_usd=stake_usd) if asks else Fill(0, 0, float("nan"), 0, False)
    if fill.shares <= 0:
        nan = float("nan")
        return Evaluation(side, q, q_low, best_bid, best_ask, mid, None, fill, nan, nan, nan, nan, nan, nan, 0.0, nan)
    fee_ps = fee.per_share(fill.avg_price)
    p_eff = fill.avg_price + fee_ps
    ev_net = q - p_eff
    breakdown = {
        "diferencia_vs_medio": q - mid if mid is not None else float("nan"),
        "spread_medio_a_ask": (best_ask - mid) if mid is not None else 0.0,
        "deslizamiento": fill.avg_price - best_ask,
        "comision": fee_ps,
        "ev_neto": ev_net,
    }
    return Evaluation(
        side=side, q=q, q_low=q_low, best_bid=best_bid, best_ask=best_ask, mid=mid,
        spread=(best_ask - best_bid) if (best_bid is not None) else None, fill=fill,
        fee_per_share=fee_ps, diff_prob=(q - mid) if mid is not None else float("nan"),
        ev_gross=q - best_ask, ev_net=ev_net, ev_net_low=q_low - p_eff, roi_net=ev_net / p_eff,
        kelly=kelly_fraction(q_low, p_eff), slippage=fill.avg_price - best_ask, cost_breakdown=breakdown,
    )


# --------------------------------------------------------------------------------------
# Clasificación y ranking
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Thresholds:
    min_ev_net: float = 0.03  # USD por acción
    min_ev_net_low: float = 0.0
    watch_diff: float = 0.05
    max_spread: float = 0.10
    min_depth_usd: float = 50.0
    min_hours_to_close: float = 1.0
    max_ambiguity: float = 0.25
    min_segment_n: int = 60
    max_segment_ece: float = 0.05


@dataclass
class SegmentStats:
    """Desempeño histórico fuera de muestra del segmento (estación × plazo) frente al mercado."""

    n_events: int = 0
    logloss_diff_vs_market: float = float("nan")  # modelo - mercado (negativo = mejor)
    ci_hi: float = float("nan")  # cota superior del IC 95 % de esa diferencia
    ece: float = float("nan")

    @property
    def validated(self) -> bool:
        return self.n_events > 0 and self.ci_hi < 0


def classify(ev: Evaluation, depth_usd: float, hours_to_close: float, ambiguity: float,
             seg: SegmentStats, th: Thresholds = Thresholds()) -> tuple[str, list[str]]:
    reasons = []
    if not np.isfinite(ev.ev_net):
        return "no_accionable", ["sin liquidez del lado de venta"]
    blocks = []
    if ev.spread is not None and ev.spread > th.max_spread:
        blocks.append(f"spread {ev.spread:.2f} > {th.max_spread:.2f}")
    if depth_usd < th.min_depth_usd:
        blocks.append(f"profundidad {depth_usd:.0f} USD < {th.min_depth_usd:.0f}")
    if hours_to_close < th.min_hours_to_close:
        blocks.append("muy cerca del cierre")
    if ambiguity > th.max_ambiguity:
        blocks.append("riesgo de resolución ambigua alto")
    edge_ok = ev.ev_net >= th.min_ev_net and ev.ev_net_low > th.min_ev_net_low
    if edge_ok and not blocks:
        if (seg.validated and seg.n_events >= th.min_segment_n
                and np.isfinite(seg.ece) and seg.ece <= th.max_segment_ece):
            return "candidata_validada", [f"EV neto {ev.ev_net:+.3f}; segmento validado (n={seg.n_events})"]
        reasons.append(f"EV neto {ev.ev_net:+.3f}, cota inferior {ev.ev_net_low:+.3f}")
        reasons.append("segmento sin ventaja validada frente al mercado")
        return "candidata", reasons
    if abs(ev.diff_prob) >= th.watch_diff or ev.ev_net >= 0.01:
        if not edge_ok:
            reasons.append(f"EV neto {ev.ev_net:+.3f} o su cota inferior {ev.ev_net_low:+.3f} insuficientes")
        return "vigilar", reasons + blocks
    return "no_accionable", reasons + blocks


def opportunity_score(ev: Evaluation, depth_usd: float, hours_to_close: float, ambiguity: float,
                      seg: SegmentStats, sigma_c: float) -> tuple[float, dict]:
    """Puntuación 0-100 para ordenar (no es una probabilidad). Devuelve también cada factor."""
    if not np.isfinite(ev.ev_net_low):
        return 0.0, {}
    r_low = max(ev.ev_net_low, 0.0) / max(ev.fill.avg_price + ev.fee_per_share, 1e-3)
    f = {
        "edge": float(np.tanh(r_low / 0.15)),
        "calibracion": float(np.exp(-(seg.ece if np.isfinite(seg.ece) else 0.10) / 0.05)),
        "validacion": 1.0 if seg.validated else 0.5,
        "liquidez": float(min(1.0, depth_usd / 500.0)),
        "spread": float(max(0.0, 1.0 - (ev.spread or 0.0) / 0.10)),
        "tiempo": float(np.clip(hours_to_close / 6.0, 0, 1) * (1.0 if hours_to_close <= 72 else 0.8)),
        "ambiguedad": float(1.0 - ambiguity),
        "incertidumbre": float(1.0 / (1.0 + max(sigma_c - 1.0, 0.0) / 2.0)),
    }
    return float(100 * np.prod(list(f.values()))), f


def depth_within(asks: Sequence[tuple[float, float]], cents: float = 0.02) -> float:
    """USD disponibles hasta `cents` por encima del mejor ask."""
    if not asks:
        return 0.0
    cap = asks[0][0] + cents + 1e-9
    return float(sum(p * s for p, s in asks if p <= cap))


def simulate_portfolio(positions: list[dict], n_sims: int = 20000, seed: int = 0) -> dict:
    """Monte Carlo de P&L. Cada posición: event, outcome_probs (vector), bracket, shares, cost.

    Dentro de un evento los intervalos son excluyentes: se simula un único resultado por evento.
    """
    rng = np.random.default_rng(seed)
    events = {}
    for p in positions:
        events.setdefault(p["event"], p["outcome_probs"])
    draws = {e: rng.choice(len(pr), size=n_sims, p=np.asarray(pr) / np.sum(pr)) for e, pr in events.items()}
    pnl = np.zeros(n_sims)
    for p in positions:
        win = draws[p["event"]] == p["bracket"]
        payout = p["shares"] if p.get("side", "YES") == "YES" else 0.0
        if p.get("side", "YES") == "YES":
            pnl += np.where(win, payout, 0.0) - p["cost"]
        else:
            pnl += np.where(~win, p["shares"], 0.0) - p["cost"]
    return dict(mean=float(pnl.mean()), sd=float(pnl.std()), p_loss=float((pnl < 0).mean()),
                var_5=float(np.quantile(pnl, 0.05)), q95=float(np.quantile(pnl, 0.95)), samples=pnl)
