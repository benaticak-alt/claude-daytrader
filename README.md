# claude-daytrader

An autonomous US-equities trading system built to answer one question honestly:
**is there retail-accessible edge on free data — and can I trust my own
measurement of it?**

For price-and-volume strategies the answer is **no** — four hand-written
strategies, three machine-learned models, ~25,000 backtested trades and
~700,000 out-of-sample predictions, all negative after costs. One
**event-driven** signal (SEC Form 4 insider buying) survives at about
**+1% per trade**, measured across 66,188 events on every US issuer the SEC
has, and is in forward shadow testing rather than trading.

The second question is the actual product. This repo is a measurement system,
and the most useful thing in it is the catalogue of illusions it caught —
several of them my own: two lookahead leaks in my own features, a wall-clock bug
that silently invalidated a two-year backtest, a skill-free model that passed the
deployment gate on pure bull-market drift, a t-statistic I overstated threefold,
and a $3,500 live "loss" that turned out to be the market.

> Paper trading only. Not financial advice. The headline finding is that most of
> these strategies **lose** money after costs, and the one that doesn't is small.

## Findings

| Approach | Sample | Result (per $1k, after costs) |
|---|---|---|
| VWAP/RSI momentum rule | 4,506 backtested + 90 live/shadow | **−$0.30 to −$1.13** |
| Opening range breakout | 3,422 backtested | **−$0.51** |
| VWAP mean reversion | 2,182 backtested | **−$0.47** |
| Time-of-day strategy router | 2,820 backtested | **−$0.41** |
| GBM, ±1 ATR / 1h label | 331k OOS predictions, 6 folds | AUC 0.527 (stable) — **−$0.47** |
| GBM, ±2 ATR / 4h label | 331k OOS predictions | AUC 0.564 — learned *volatility*, not direction |
| GBM, daily ±1.5 ATR / 10d | 32.5k OOS predictions | AUC 0.504 — "+$6.25" that was **beta, not alpha** |
| Post-earnings drift (PEAD) | 80,084 announcements | **+$1.72** top quintile, no decile monotonicity — **rejected** |
| **SEC Form 4 insider buying** | **66,188 events, 6,400 issuers** | **≈ +$11 excess, month-clustered t = +3.4** |

### The one that survived

Open-market insider purchases, measured against a symbol- and year-matched
control so both market drift and stock selection difference out. Every filter
was taken from the literature *before* testing, not fitted:

| Filter | Why | Effect |
|---|---|---|
| Officer or director | 10%-owner-only filers carry no information | those: t = +0.9 |
| Not "routine" | Cohen-Malloy-Pomorski: same calendar month 3 years running = a schedule, not information | routine: t = −0.8 |
| Not Rule 10b5-1 | scheduled months in advance by construction | ~3% of buys |
| ≥ $100k, ≥ $1M/day volume | t rose monotonically with size; thin-name fills are fiction | — |
| Paid within 10% of market | a deep discount is a placement coded P, not conviction | — |

**Survivorship is corrected, not assumed.** Alpaca serves history for delisted
assets, so 1,635 symbols whose price series simply ends — insiders buying
companies that later disappeared — are *in* the sample (16,118 events). The bias
turned out smaller than feared: those events still show **+$8.51 excess**
against +$13.00 for symbols still trading.

**The t-statistic is the interesting part.** The study prints t = +8.0. That
number is inflated, and finding out why is the most useful thing in this repo:
it corrects for overlapping holds *within* a symbol but not for clustering
*across* symbols in calendar time — insiders buy during the same selloffs, so
hundreds of "independent" events are one bet on one month. Clustered by calendar
month the honest figure is **t = +3.41** (79 months, 62% positive, stationary
bootstrap 95% CI [+$5.08, +$17.13]). It survives dropping the best month
(t = +3.27), excluding all of 2020 (+3.30), the 2024+ holdout alone (+2.06),
and round-trip costs to ~40bp.
`insider_significance.py` prints all three estimators side by side; nothing in
this repo quotes the raw one.

**At portfolio level, honestly:** 20 slots, half of equity deployed, marked to
market daily → **17.9% CAGR, −31.5% max drawdown, Sharpe 1.13**, against SPY's
13.5% / −34.2% / 0.70 over 2020-2026. A few points a year over the index at
comparable risk. Every account-level lever was scored on 2020-23 and again on
2024-26 as a holdout (`insider_sweep.py`): 20 slots beat 10 on both; longer
holds, asymmetric barriers and risk-parity sizing were noise or worse.

**Forward testing cannot confirm this, and that is a finding too.** Per-trade
dispersion is ~12.5% against a ~1% edge, so resolving it at 2 SE needs ~630
trades — roughly four years at the live rate. At portfolio level one year of
data gives SE(Sharpe) ≈ 1.25, so 1.05 is indistinguishable from zero. The
13,000-trade backtest is the strongest evidence that will ever exist for this
strategy; live testing can only confirm implementation fidelity and catch gross
breakage. Saying so is more useful than promising a verdict that cannot arrive.

### Three results worth the whole project

1. **A real signal that cannot pay its costs.** The intraday models found a
   genuinely stable signal — AUC above 0.5 in all twelve walk-forward folds —
   worth ≈ $0.07/trade gross against a $0.40 round-trip cost. Edge exists;
   economics don't.
2. **Sample size is everything.** The breakout strategy measured **+$2.59/trade
   over 19 live shadow trades** and **−$0.23 over 1,984 backtested trades**.
   Every strategy's apparent edge shrank monotonically as its sample grew.
3. **Beta masquerading as alpha, twice.** The daily model passed the original
   gate at +$6.25/trade until an every-bar baseline showed that buying
   *everything* earned +$5.66 over the same window; its picks were −$2.50
   *worse* than indiscriminate buying. The gate now requires excess over that
   baseline at t ≥ 2. The same illusion returned in reverse live: the insider
   book showed **−$3,515 over 58 trades**, which reads as a dead strategy — but
   SPY fell 2.06% and IWM 1.71% across the same holding windows, leaving an
   excess of −0.71% at t = +0.21. Raw P&L measures the market; the backtest
   measured excess over a control. `forward_report.py` now reports both.

## Architecture

```
DataFeed ─> ContextBuilder ─> Decider (rule|orb|meanrev|scheduled|insider|insider_regime|ml|ollama|claude) ─> RiskGate ─> Executor (Alpaca paper)
   │                                                                                       │            │
   └── data-quality gate                                                                   └────────────┴─> JSONL logs
```

- **Deciders propose, deterministic code disposes.** Every strategy — the LLM
  included — emits a structured thesis (direction, confidence, invalidation,
  size). A deterministic gate approves, shrinks or refuses: confidence floor,
  position caps, daily-loss kill switch, PDT compliance, end-of-day flatten,
  half-of-cash ceiling. It **fails closed** on any missing input, and a decider
  cannot influence its own position size. Strategies may declare `gate_params`
  to widen their own caps — a 21-day event strategy cannot live under intraday
  limits — but never past the half-of-cash rule or the kill switch.
- **Data-quality gate before the model.** Stale quotes, zero asks (Alpaca's free
  feed really does return them after hours), wide spreads or thin history drop a
  symbol from the cycle. A model reasoning over bad data produces fictional edge
  that looks real in the P&L.
- **The model's own verdict is binding.** `train_model.py` writes
  `deployable: false` into the artifact when walk-forward evaluation fails, and
  the live decider refuses such a model — and any model whose feature schema the
  live context cannot supply (no silent NaN-filling).
- **Shadow / observe mode.** Any set of strategies runs in parallel on identical
  live data with isolated virtual books, modeled slippage and the same risk
  gate, logging what they *would* have done while one or zero of them trades.
  Books and decider state persist across restarts — a 21-day hold outlives any
  process.
- **Backtests replay the production code.** Same decider classes, context
  builder, risk gate, slippage model and end-of-day flatten — a ranking device,
  not a parallel invention that can flatter itself.

## Rigor mechanics (the part that caught the bugs)

- **Leakage auditor** (`audit_dataset.py`) — caught an opening-range feature
  visible before the range closed, and a mislabeled overnight-gap feature.
- **Walk-forward only**, expanding window, embargo ≥ label lookahead. Never
  random CV. Account-level levers get an explicit fit/holdout split.
- **Triple-barrier labels** with realized per-trade outcomes (a stop-out and a
  flat expiry are both "label 0" but cost different money), ATR-scaled so the
  model cannot just learn which ticker is volatile; daily labels model
  **gap-through fills** — a gap past your stop fills at the open, not the stop.
- **Entry timing is adversarial to itself.** Form 4s cluster after 16:00, so
  entering at the filing-day close is lookahead; moving to the next open halved
  the apparent edge. Daily bars are split- and dividend-adjusted — unadjusted
  bars turned splits into 2,000% "returns" and produced a 185% CAGR that was
  pure artifact. Form 4 prices are as-traded, so the paid-vs-market check uses
  *unadjusted* closes.
- **Snapshot-time routing.** The time-of-day router once read the wall clock,
  which in a backtest applied one strategy to two years of bars. The tell: a
  router whose results were byte-identical to one of its components.
- **Single-instance lock.** Two bots sharing the state files corrupt the record
  rather than failing loudly. Three Windows details, each found by a test:
  `OpenProcess` succeeding is not proof of life (a handle keeps an exited
  process queryable — use `GetExitCodeProcess`); an alive-but-uninspectable PID
  is resolved by boot time, or the bot refuses to start after a reboot; and
  liveness evidence must beat the boot-time heuristic, not the reverse.
- **178 tests across eight suites**, including adversarial risk-gate tests
  (oversized orders, missing account data, kill switch, PDT edges), lock
  semantics, and a proof that observe mode places zero orders — the test
  executor raises on any order attempt.

## Running it

Requires a free Alpaca paper account. Copy `.env.example` → `.env`, add keys.

```
pip install -r requirements.txt
python check_connection.py     # read-only: keys, data feed, quality gate
python health_check.py         # is it alive? lock, log freshness, dead symbols
python dryrun.py --cycles 5    # full chain, synthetic data, mock broker
python main.py                 # the loop (observe mode by default = no orders)
daytrade.bat                   # menu launcher for all of the above
```

Research pipeline — intraday and model work:

```
python build_dataset.py --years 2     # triple-barrier labels
python audit_dataset.py               # leakage audit: run before believing anything
python train_model.py                 # walk-forward training + deployment verdict
python backtest.py --years 2          # replay history through the live code path
```

Event-signal pipeline — the insider study:

```
python fetch_insider_bulk.py          # SEC bulk Form 3/4/5 data sets, 38 quarters
python build_insider_universe.py      # -> 88,869 buy events, routine/opportunistic classes
python fetch_daily_universe.py        # split-adjusted daily bars incl. delisted symbols
python insider_universe_study.py --entry open1   # control-matched, by slice
python insider_significance.py        # month-clustered t, bootstrap, cost sensitivity
python insider_portfolio_sim.py --mtm # account level, marked to market
python insider_sweep.py               # levers, fit vs holdout
python forward_report.py              # live shadow books vs SPY/IWM + uptime
```

SEC data is public EDGAR — set `SEC_USER_AGENT` in `.env` with your contact
info, as the SEC requires. No paid data source is used anywhere in this repo.

## Honest limitations

- Free-tier IEX quotes are a partial view of national volume; modeled fills are
  optimistic; no borrow, halts, or overnight risk beyond the modeled gaps. These
  biases *flatter* the strategies, which strengthens the negative results and
  weakens the positive one.
- The insider result is small, and three months of live data cannot confirm it
  (see above). Treat the backtest as the evidence and the live books as a
  fidelity check.
- The regime-filtered variant of the insider strategy is currently doing *worse*
  than the plain one live — it stopped entering during the autumn decline and
  missed the rebound. Three monthly observations, so a flag rather than a
  verdict, which is exactly why it runs as a second shadow instead of a
  promotion.
- One LLM decider (Claude) exists and runs through the same gate; it was not
  part of the measured comparison because per-cycle inference costs money and
  the free baselines never earned the right to a paid challenger.

## License

MIT — see [LICENSE](LICENSE). Use anything here; the measurement machinery is
the part worth taking, not the strategies.
