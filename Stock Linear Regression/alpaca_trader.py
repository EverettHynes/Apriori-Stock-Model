#!/usr/bin/env python3
"""
Paper-trade the Apriori model through Alpaca (PAPER ACCOUNT ONLY).

Commands
--------
  python alpaca_trader.py run [--dry-run]    one trading cycle (what GitHub Actions calls)
  python alpaca_trader.py report             summarize all trades so far (+ charts)

One cycle = (1) close the positions the previous cycle opened,
            (2) pull fresh 5-minute bars, build the SAME features used in training,
            (3) score the saved rules, (4) open up to MAX_POSITIONS new trades.
The model predicts 30-minute moves, so schedule cycles ~30 minutes apart.

Safety: paper=True is hard-coded. Use a DEDICATED paper account for this bot.

Environment variables
---------------------
  ALPACA_API_KEY, ALPACA_SECRET_KEY   paper-trading keys (GitHub repo secrets)
  SYMBOLS          default AAPL,SLB,HAL,COP,PSX   (must match what the model trained on)
  TRADE_NOTIONAL   dollars per trade, default 1000
  MAX_POSITIONS    max simultaneous new trades per cycle, default 2
  ALLOW_SHORT      true/false, default true
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import train_apriori_trader as tat   # same feature + scoring code as training

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "run_output" / "train_20261120_122951" / "model.json"
STATE_PATH = HERE / "state" / "open_positions.json"
LOG_DIR = HERE / "logs"
TRADE_LOG = LOG_DIR / "trade_log.csv"
RUN_LOG = LOG_DIR / "run_log.txt"

SYMBOLS = [s.strip().upper() for s in os.getenv("SYMBOLS", "AAPL,SLB,HAL,COP,PSX").split(",")]
NOTIONAL = float(os.getenv("TRADE_NOTIONAL", "1000"))
MAX_POSITIONS = int(os.getenv("MAX_POSITIONS", "2"))
ALLOW_SHORT = os.getenv("ALLOW_SHORT", "true").lower() == "true"

BAR = pd.Timedelta(minutes=5)
ENTRY_FIRST_MIN = 10 * 60 + 5     # 10:05 ET: first completed bar of the training window is 10:00
ENTRY_LAST_MIN = 15 * 60 + 15     # 15:15 ET: later entries could not be closed before the bell
MAX_DATA_AGE = pd.Timedelta(minutes=20)
FILL_TIMEOUT = 45


# ----------------------------------------------------------------------------
def say(msg, summary=None):
    line = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S}Z | {msg}"
    print(line, flush=True)
    LOG_DIR.mkdir(exist_ok=True)
    with open(RUN_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    p = os.getenv("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.write((summary or msg) + "\n\n")


def load_state():
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except Exception:
            say("WARNING: state file unreadable, starting with no open positions")
    return {"positions": []}


def save_state(state):
    STATE_PATH.parent.mkdir(exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def append_trade(row):
    LOG_DIR.mkdir(exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(TRADE_LOG, mode="a", header=not TRADE_LOG.exists(), index=False)


# ----------------------------------------------------------------------------
# Market data -> the same features the model was trained on
# ----------------------------------------------------------------------------
def fetch_bars(data_client, symbols, now):
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    req = StockBarsRequest(symbol_or_symbols=symbols,
                           timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                           start=(now - pd.Timedelta(days=6)).to_pydatetime(),
                           end=now.to_pydatetime(),
                           feed=DataFeed.IEX)     # free feed; training volumes look like IEX
    bars = data_client.get_stock_bars(req).df
    if bars.empty:
        return bars
    return bars.reset_index()    # columns: symbol, timestamp, open, high, low, close, volume, ...


def make_live_frame(bars, now):
    """Rebuild the training columns from raw OHLCV bars.
    recent_return_pct = % change of close over the last 30 min (verified against training data)
    range_pct         = (high-low)/close in %  (the bar's range)"""
    b = bars.rename(columns={"timestamp": "ts_utc"}).copy()
    b["ts_utc"] = pd.to_datetime(b["ts_utc"], utc=True)
    b = b[b["ts_utc"] + BAR <= now]                      # completed bars only
    b = b.sort_values(["symbol", "ts_utc"])
    parts = []
    for _, s in b.groupby("symbol"):
        past = s[["ts_utc", "close"]].rename(columns={"ts_utc": "t_past", "close": "close_past"})
        s = s.assign(t_target=s["ts_utc"] - pd.Timedelta(minutes=30))
        m = pd.merge_asof(s.sort_values("t_target"), past, left_on="t_target", right_on="t_past",
                          direction="backward", tolerance=BAR)
        m["recent_return_pct"] = (m["close"] / m["close_past"] - 1) * 100
        parts.append(m)
    if not parts:
        return pd.DataFrame()
    b = pd.concat(parts)
    b["range_pct"] = (b["high"] - b["low"]) / b["close"] * 100
    b = b.rename(columns={"close": "current_close"})
    ny = b["ts_utc"].dt.tz_convert("America/New_York")
    b = b[(ny.dt.hour * 60 + ny.dt.minute) >= 10 * 60]   # training days start at 10:00 ET
    return b[["symbol", "ts_utc", "current_close", "volume", "recent_return_pct", "range_pct"]]\
        .sort_values(["symbol", "ts_utc"]).reset_index(drop=True)


def compute_signals(model, live):
    """Returns (table for latest bar of each symbol, latest timestamp)."""
    feats = tat.build_features(live)
    latest = feats["ts_utc"].max()
    cur = feats[feats["ts_utc"] == latest].reset_index(drop=True)
    items = tat.to_items(cur, model["edges"])
    l, s = tat.score_bars(model["rules"], items)
    cur["long_score"], cur["short_score"] = l, s
    cur["action"] = np.where(l > s, "BUY", np.where(s > l, "SHORT", "-"))
    cur["score"] = np.maximum(l, s)
    reasons = []
    for i, row in cur.iterrows():
        active = {c for c in items.columns if items.at[i, c]}
        miss = [f for f in tat.NUMERIC_FEATURES if pd.isna(row[f])]
        if row.action != "-":
            side = "long" if row.action == "BUY" else "short"
            hits = [r for r in model["rules"] if r["side"] == side and set(r["antecedent"]) <= active]
            best = max(hits, key=lambda r: r["train_confidence"] * r["valid_mean_net"])
            reasons.append(f"{len(hits)} {side} rule(s) matched; best: IF {' & '.join(best['antecedent'])}")
        else:
            best = max(model["rules"], key=lambda r: len(set(r["antecedent"]) & active) / len(r["antecedent"]))
            got = len(set(best["antecedent"]) & active)
            txt = f"no rule matched (closest matched {got}/{len(best['antecedent'])} conditions)"
            if miss:
                txt += f"; features unavailable: {', '.join(miss)}"
            reasons.append(txt)
    cur["reason"] = reasons
    return cur, latest


# ----------------------------------------------------------------------------
# Broker helpers
# ----------------------------------------------------------------------------
def _status(o):
    return str(getattr(o.status, "value", o.status)).lower()


def wait_fill(trading, order_id, timeout=FILL_TIMEOUT):
    t0 = time.time()
    while time.time() - t0 < timeout:
        o = trading.get_order_by_id(order_id)
        st = _status(o)
        if st == "filled" and o.filled_avg_price:
            return float(o.filled_avg_price)
        if st in ("canceled", "cancelled", "rejected", "expired"):
            return None
        time.sleep(2)
    return None


def close_old_positions(trading, state, now):
    still_open = []
    for p in state["positions"]:
        try:
            o = trading.close_position(p["symbol"])
            oid = getattr(o, "id", None) or (o.get("id") if isinstance(o, dict) else None)
            px = wait_fill(trading, oid) if oid else None
        except Exception as e:
            say(f"Could not close {p['symbol']}: {e}  (will retry next cycle)")
            still_open.append(p)
            continue
        if px is None:
            say(f"WARNING: close order for {p['symbol']} not confirmed filled; keeping it in state")
            still_open.append(p)
            continue
        sign = 1 if p["side"] == "BUY" else -1
        pnl = sign * (px - p["entry_price"]) * p["qty"]
        pct = sign * (px / p["entry_price"] - 1) * 100
        append_trade({"entry_time": p["entry_time"], "exit_time": f"{now:%Y-%m-%d %H:%M:%S}",
                      "symbol": p["symbol"], "side": p["side"], "qty": p["qty"],
                      "entry_price": p["entry_price"], "exit_price": px,
                      "pnl_usd": round(pnl, 2), "pnl_pct": round(pct, 4), "score": p.get("score"),
                      "rule": p.get("rule")})
        say(f"CLOSED {p['side']} {p['qty']} {p['symbol']}  entry {p['entry_price']:.2f} -> "
            f"exit {px:.2f}   P&L {pnl:+.2f} USD ({pct:+.3f}%)")
    state["positions"] = still_open


def open_new_positions(trading, picks, state, now):
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest
    for _, r in picks.iterrows():
        qty = int(NOTIONAL // r.current_close)
        if qty < 1:
            say(f"Skip {r.symbol}: ${NOTIONAL:.0f} buys less than 1 share at {r.current_close:.2f}")
            continue
        side = OrderSide.BUY if r.action == "BUY" else OrderSide.SELL
        try:
            o = trading.submit_order(MarketOrderRequest(
                symbol=r.symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY,
                client_order_id=f"apr-{now:%Y%m%d%H%M}-{r.symbol}"))
            px = wait_fill(trading, o.id)
        except Exception as e:
            say(f"ORDER FAILED {r.action} {r.symbol}: {e}")
            continue
        if px is None:
            say(f"WARNING: {r.action} {r.symbol} not filled within {FILL_TIMEOUT}s; cancelling")
            try:
                trading.cancel_order_by_id(o.id)
            except Exception:
                pass
            continue
        state["positions"].append({"symbol": r.symbol, "side": r.action, "qty": qty,
                                   "entry_time": f"{now:%Y-%m-%d %H:%M:%S}", "entry_price": px,
                                   "order_id": str(o.id), "score": float(r.score), "rule": r.reason})
        say(f"OPENED {r.action} {qty} {r.symbol} @ {px:.2f}   ({r.reason})")


# ----------------------------------------------------------------------------
def cmd_run(args):
    now = pd.Timestamp(args.now, tz="UTC") if args.now else pd.Timestamp.now(tz="UTC")
    offline = bool(args.bars_csv)
    key, sec = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not offline and not (key and sec):
        say("ERROR: ALPACA_API_KEY / ALPACA_SECRET_KEY are not set. Add them as GitHub repo "
            "secrets (or environment variables locally).")
        return 1
    say(f"===== RUN START {now:%Y-%m-%d %H:%M}Z | dry_run={args.dry_run} | symbols={SYMBOLS} =====")

    model = json.loads(MODEL_PATH.read_text())
    tat.USE_SYMBOL_ITEMS = model["settings"].get("use_symbol_items", False)
    if not model["rules"]:
        say("ERROR: model has 0 rules; retrain (see diagnostics.txt of the training run).")
        return 1

    trading = data = None
    if not offline:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient
        trading = TradingClient(key, sec, paper=True)              # PAPER ONLY
        data = StockHistoricalDataClient(key, sec)
        clock = trading.get_clock()
        if not clock.is_open:
            state = load_state()
            say(f"Market is closed (next open {clock.next_open}). No trading this cycle."
                + (f" NOTE: {len(state['positions'])} position(s) still open from earlier." if state["positions"] else ""))
            return 0
        acct = trading.get_account()
        say(f"Account status={acct.status} equity=${float(acct.equity):,.2f} "
            f"shorting_enabled={acct.shorting_enabled}")
        if getattr(acct, "trading_blocked", False):
            say("ERROR: account trading is blocked.")
            return 1

    state = load_state()
    # 1) close what the previous cycle opened
    if args.dry_run:
        for p in state["positions"]:
            say(f"[dry-run] would close {p['side']} {p['qty']} {p['symbol']}")
    elif state["positions"]:
        close_old_positions(trading, state, now)
        save_state(state)

    # 2) entry window
    ny = now.tz_convert("America/New_York")
    mins = ny.hour * 60 + ny.minute
    if not (ENTRY_FIRST_MIN <= mins <= ENTRY_LAST_MIN):
        say(f"Outside entry window (now {ny:%H:%M} ET; new trades only 10:05-15:15 ET). "
            "Existing positions were closed; nothing opened.")
        return 0

    # 3) data -> features -> signals
    bars = pd.read_csv(args.bars_csv) if offline else fetch_bars(data, SYMBOLS, now)
    if bars is None or bars.empty:
        say("ERROR: no bars returned from the data API.")
        return 1
    live = make_live_frame(bars, now)
    if live.empty:
        say("ERROR: no usable completed bars after filtering.")
        return 1
    cur, latest = compute_signals(model, live)
    age = now - latest
    say(f"Latest completed bar starts {latest:%H:%M}Z ({age.total_seconds() / 60:.0f} min ago); "
        f"{len(cur)} of {len(SYMBOLS)} symbols have it")
    for s in set(SYMBOLS) - set(cur.symbol):
        say(f"   {s}: no bar for this interval (thin IEX trading?) -> cannot score")
    if age > MAX_DATA_AGE:
        say(f"ERROR: data is {age} old (> {MAX_DATA_AGE}); not trading on stale data.")
        return 1
    for _, r in cur.iterrows():
        say(f"   {r.symbol:5} close={r.current_close:8.2f} -> {r.action:5} | {r.reason}")

    cand = cur[cur.action != "-"]
    if not ALLOW_SHORT:
        cand = cand[cand.action == "BUY"]
    picks = cand.sort_values("score", ascending=False).head(MAX_POSITIONS)
    if picks.empty:
        say("NO TRADES this cycle: no stock matched a profitable rule (reasons listed above).")
        return 0

    # 4) place trades
    if args.dry_run:
        for _, r in picks.iterrows():
            say(f"[dry-run] would {r.action} {int(NOTIONAL // r.current_close)} {r.symbol} @ ~{r.current_close:.2f}")
    else:
        open_new_positions(trading, picks, state, now)
        save_state(state)
    say("===== RUN COMPLETE =====")
    return 0


# ----------------------------------------------------------------------------
def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not TRADE_LOG.exists():
        print("No trades recorded yet (logs/trade_log.csv missing).")
        return 0
    t = pd.read_csv(TRADE_LOG, parse_dates=["entry_time", "exit_time"]).sort_values("exit_time")
    lines = [f"Trades: {len(t)}   win rate: {(t.pnl_usd > 0).mean():.1%}",
             f"Total P&L: {t.pnl_usd.sum():+.2f} USD   avg per trade: {t.pnl_pct.mean():+.4f}%",
             f"Best/worst trade: {t.pnl_usd.max():+.2f} / {t.pnl_usd.min():+.2f} USD",
             "Backtest expectation from training was about -0.035% per trade (no proven edge).", "",
             "By symbol/side:",
             t.groupby(["symbol", "side"]).agg(trades=("pnl_usd", "size"), pnl_usd=("pnl_usd", "sum"),
                                              avg_pct=("pnl_pct", "mean")).round(3).to_string()]
    out = "\n".join(lines)
    print(out)
    (LOG_DIR / "weekly_report.txt").write_text(out, encoding="utf-8")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(t.exit_time, t.pnl_usd.cumsum(), "k", lw=2)
    ax[0].axhline(0, color="gray")
    ax[0].set_title("Cumulative paper P&L (USD)")
    fig.autofmt_xdate()
    ax[1].hist(t.pnl_pct, bins=30, color="#4C78A8")
    ax[1].axvline(0, color="k")
    ax[1].set_title("Return per trade (%)")
    fig.tight_layout()
    fig.savefig(LOG_DIR / "weekly_report.png", dpi=130)
    print(f"\nSaved {LOG_DIR / 'weekly_report.png'} and weekly_report.txt")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dry-run", action="store_true", help="score and print, place no orders")
    r.add_argument("--bars-csv", help="TEST HOOK: read bars from a CSV instead of Alpaca")
    r.add_argument("--now", help="TEST HOOK: pretend the time is this UTC ISO timestamp")
    sub.add_parser("report")
    args = p.parse_args()
    try:
        code = cmd_run(args) if args.cmd == "run" else cmd_report(args)
    except Exception:
        say("UNEXPECTED CRASH:\n" + traceback.format_exc())
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
