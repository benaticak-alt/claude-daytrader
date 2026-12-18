"""Forward-test report for the shadow strategies — benchmark-relative.

    python forward_report.py                 # all strategies
    python forward_report.py --strategy insider --since 2026-09-27

RAW SHADOW P&L IS MISLEADING AND THIS EXISTS TO FIX THAT. The backtest measured
*excess over a symbol- and period-matched control*; the live books measure raw
dollars, which carry the market along with them. On 2026-12-18 the insider book
showed -$3,478 over 64 trades, which reads like a failed strategy — but SPY fell
1.85% and IWM 1.55% over the same holding windows, so the excess was -0.3% with
t = -0.20: indistinguishable from zero, not a failure. Judging the forward test
on raw P&L would have retired a strategy on the market's behaviour.

So every figure here is reported three ways:
    raw        what the book actually made
    vs SPY     excess over the index across each trade's own holding window
    vs IWM     the same against small caps, which is the closer comparator -
               these are mostly small and mid caps

And two honesty rails carried over from insider_significance.py:
  * t-stats are clustered BY CALENDAR MONTH, never per-trade. Events cluster in
    time, so per-trade t is inflated roughly threefold.
  * the number of trades needed to resolve the measured edge is printed, so a
    verdict is never implied from a sample that cannot support one.

UPTIME is reported too. The bot only runs while the user is logged in, so
market-hours coverage is partial, and a month-long gap leaves positions
unmanaged rather than merely unrecorded.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config
from alpaca.data.enums import Adjustment
from alpaca.data.enums import DataFeed as AlpacaFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

BENCHMARKS = ("SPY", "IWM")


def load_trades(since: str | None) -> pd.DataFrame:
    """Reconstruct closed round trips per strategy from the decision log."""
    opens: dict[tuple[str, str], tuple] = {}
    rows, cycles = [], []
    with open(config.DECISION_LOG, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            ts = datetime.fromisoformat(r["ts"]).astimezone()
            if since and ts.strftime("%Y-%m-%d") < since:
                continue
            cycles.append(ts)
            for name, sh in (r.get("shadow") or {}).items():
                if not isinstance(sh, dict):
                    continue
                for e in sh.get("events", []):
                    key = (name, e["symbol"])
                    if e["action"] == "buy":
                        opens[key] = (ts, e["price"])
                    else:
                        o = opens.pop(key, None)
                        if o is None or e.get("pnl") is None:
                            continue        # opened before the window we are reading
                        rows.append({
                            "strategy": name, "symbol": e["symbol"],
                            "entry_ts": o[0], "exit_ts": ts,
                            "entry": o[1], "exit": e["price"], "pnl": e["pnl"],
                            "action": e["action"],
                        })
    df = pd.DataFrame(rows)
    if not df.empty:
        # Timestamps arrive tz-aware and the offset shifts across DST, so pandas
        # keeps the column as objects. Normalise to naive local time.
        for col in ("entry_ts", "exit_ts"):
            df[col] = pd.to_datetime(
                df[col].map(lambda t: t.replace(tzinfo=None)))
        df["ret"] = df["exit"] / df["entry"] - 1
        df["held_days"] = (df["exit_ts"] - df["entry_ts"]).dt.days
        df["month"] = df["exit_ts"].dt.strftime("%Y-%m")
    return df, cycles, opens


def benchmark_closes(start: datetime) -> dict[str, pd.Series]:
    c = StockHistoricalDataClient(config.ALPACA_API_KEY, config.ALPACA_SECRET_KEY)
    data = c.get_stock_bars(StockBarsRequest(
        symbol_or_symbols=list(BENCHMARKS), timeframe=TimeFrame.Day,
        start=start - timedelta(days=10),
        end=datetime.now(timezone.utc) - timedelta(minutes=20),
        feed=AlpacaFeed.SIP, adjustment=Adjustment.ALL)).data
    return {s: pd.Series(
        [b.close for b in v],
        index=[pd.Timestamp(b.timestamp).tz_convert("America/New_York")
               .normalize().tz_localize(None) for b in v]) for s, v in data.items()}


def window_return(ser: pd.Series, a: datetime, b: datetime) -> float:
    """Benchmark return over the same calendar window as a trade."""
    try:
        i = ser.index.asof(pd.Timestamp(a.date()))
        j = ser.index.asof(pd.Timestamp(b.date()))
        if pd.isna(i) or pd.isna(j):
            return np.nan
        return ser[j] / ser[i] - 1
    except Exception:                                       # noqa: BLE001
        return np.nan


def tstat(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / np.sqrt(len(x)))) if sd > 0 else float("nan")


def monthly_t(df: pd.DataFrame, col: str) -> tuple[float, int]:
    """t clustered by calendar month — the only t worth quoting here."""
    m = df.groupby("month")[col].mean()
    return tstat(m.to_numpy()), len(m)


def report_strategy(df: pd.DataFrame, bm: dict[str, pd.Series], expected_pct: float) -> None:
    name = df["strategy"].iloc[0]
    n = len(df)
    print(f"\n{'=' * 78}\n{name.upper()}   {n} closed trades   "
          f"{df['exit_ts'].min():%Y-%m-%d} .. {df['exit_ts'].max():%Y-%m-%d}\n{'=' * 78}")
    print(f"  realized           {df['pnl'].sum():+10.2f}   "
          f"mean {df['pnl'].mean():+8.2f}/trade")
    print(f"  win rate           {100 * (df['pnl'] > 0).mean():9.1f}%   "
          f"median hold {int(df['held_days'].median()):3d} calendar days")

    print(f"\n  {'measure':22s} {'mean':>9s} {'month-t':>9s} {'months':>7s}")
    t, k = monthly_t(df, "ret")
    print(f"  {'raw return':22s} {100 * df['ret'].mean():+8.2f}% {t:+9.2f} {k:7d}")
    for b in BENCHMARKS:
        if b not in bm:
            continue
        col = f"ex_{b}"
        df[col] = df["ret"] - df.apply(
            lambda r: window_return(bm[b], r["entry_ts"], r["exit_ts"]), axis=1)
        t, k = monthly_t(df, col)
        print(f"  {'excess vs ' + b:22s} {100 * df[col].mean():+8.2f}% {t:+9.2f} {k:7d}")

    # What the market did, so a bad raw number is never mistaken for a bad strategy.
    for b in BENCHMARKS:
        if b in bm:
            mk = df.apply(lambda r: window_return(bm[b], r["entry_ts"], r["exit_ts"]), axis=1)
            print(f"  ({b} over the same windows: {100 * mk.mean():+.2f}%)")

    # Can this sample support a verdict at all?
    best = "ex_IWM" if "ex_IWM" in df else "ret"
    sd = df[best].std(ddof=1)
    if expected_pct and sd > 0:
        need = (2 * sd / (expected_pct / 100)) ** 2
        print(f"\n  dispersion {100 * sd:.1f}%/trade against a {expected_pct:+.1f}% expected edge")
        print(f"  -> ~{need:,.0f} trades for 2-SE resolution; {n} so far "
              f"({'NOT resolvable yet' if n < need else 'resolvable'})")

    print("\n  by month:")
    g = df.groupby("month").agg(n=("pnl", "size"), pnl=("pnl", "sum"),
                                raw=("ret", "mean"))
    if "ex_IWM" in df:
        g["ex_IWM"] = df.groupby("month")["ex_IWM"].mean()
    for m, row in g.iterrows():
        ex = f"  ex-IWM {100 * row['ex_IWM']:+6.2f}%" if "ex_IWM" in g else ""
        print(f"    {m}  n={int(row['n']):3d}  {row['pnl']:+9.2f}  "
              f"raw {100 * row['raw']:+6.2f}%{ex}")


def report_uptime(cycles: list[datetime]) -> None:
    if not cycles:
        return
    days = {c.date() for c in cycles}
    start, end = min(days), max(days)
    weekdays = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    weekdays = [d for d in weekdays if d.weekday() < 5]
    covered = [d for d in weekdays if d in days]
    print(f"\n{'=' * 78}\nUPTIME\n{'=' * 78}")
    print(f"  {len(covered)}/{len(weekdays)} weekdays had at least one cycle "
          f"({100 * len(covered) / len(weekdays):.0f}% coverage)")
    missing, runs = [d for d in weekdays if d not in days], []
    for d in missing:
        if runs and (d - runs[-1][-1]).days <= 3:
            runs[-1].append(d)
        else:
            runs.append([d])
    for r in sorted(runs, key=len, reverse=True)[:5]:
        print(f"    gap {r[0]:%Y-%m-%d} .. {r[-1]:%Y-%m-%d}  ({len(r)} weekdays)")
    if runs:
        print("  The bot runs only while the user is logged in. Gaps are not just")
        print("  missing data: open positions go unmanaged, so exits fire late.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", default="")
    p.add_argument("--since", default="")
    p.add_argument("--expected-pct", type=float, default=1.0,
                   help="edge the backtest predicts, %% per trade (insider: ~1)")
    args = p.parse_args()

    df, cycles, still_open = load_trades(args.since or None)
    if df.empty:
        print("no closed shadow trades in that window")
        return
    bm = benchmark_closes(df["entry_ts"].min().replace(tzinfo=timezone.utc))

    names = [args.strategy] if args.strategy else sorted(df["strategy"].unique())
    for name in names:
        sub = df[df["strategy"] == name].copy()
        if len(sub) < 3:
            print(f"\n{name}: {len(sub)} closed trades — too few to report")
            continue
        report_strategy(sub, bm, args.expected_pct if "insider" in name else 0.0)

    report_uptime(cycles)
    if still_open:
        print(f"\n  {len(still_open)} positions still open across all books "
              "(not included above)")


if __name__ == "__main__":
    main()
