#!/usr/bin/env python3
"""
Apriori trade-signal model for stock_model_data.db  (with logging + diagnostics)

Every run creates its own folder:   run_output/train_YYYYmmdd_HHMMSS/
    run.log           full timestamped text log (what happened, step by step)
    diagnostics.txt   plain-English findings: WHY nothing traded / what went wrong
    summary.json      machine-readable results + status (OK / WARNINGS / FAILED)
    rules.csv         every rule that survived, with train/valid/test stats
    trades_test.csv   every simulated test trade
    charts/*.png      images of the results

You can always tell a run finished: the last console/log lines are a banner
    ===== RUN COMPLETE | status: OK | ... =====
If the banner is missing, the run crashed (see run.log for the traceback).

Usage
-----
    python train_apriori_trader.py train   --db stock_model_data.db
    python train_apriori_trader.py signals --db stock_model_data.db --last 1
    python train_apriori_trader.py train --min-lift 5      # force "no rules" to see the debugger
    python train_apriori_trader.py train --verbose        # extra DEBUG detail

Requires: pandas numpy mlxtend matplotlib
"""

import argparse
import contextlib
import json
import logging
import os
import sqlite3
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Settings (all can be overridden from the command line)
# ----------------------------------------------------------------------------
MOVE_THRESHOLD = 0.10      # % move over 30 min that counts as "up"/"down"
COST_PCT = 0.03            # round-trip cost + slippage per trade, in %
N_BINS = 5                 # quantile bins per numeric feature
MIN_SUPPORT = 0.004        # itemset must appear in >= this share of train bars
MAX_LEN = 4                # max items per rule (antecedent + target)
MIN_CONFIDENCE = 0.40
MIN_LIFT = 1.15
MIN_RULE_COUNT = 60        # rule must match this many train bars
MIN_VALID_COUNT = 20       # rule must fire this often in validation
EMBARGO = pd.Timedelta(minutes=30)
TRAIN_FRAC, VALID_FRAC = 0.60, 0.20      # remainder is TEST
USE_SYMBOL_ITEMS = False   # True lets rules say "AAPL & ..." (more overfit-prone)
TOP_K = 2                  # max simultaneous trades per timestamp

REQUIRED_COLS = ["symbol", "ts_utc", "future_time", "current_close", "volume",
                 "recent_return_pct", "range_pct", "future_return_pct"]
NUMERIC_FEATURES = ["recent_return_pct", "range_pct", "rel_volume",
                    "mom_1h", "day_ret", "rel_strength", "mkt_day_ret"]
FEATURE_HELP = {
    "rel_strength": "needs >=2 symbols with data at the same timestamp",
    "mkt_day_ret": "needs >=2 symbols with data at the same timestamp",
    "mom_1h": "needs a bar from ~1 hour earlier (gap in data or start of day)",
    "rel_volume": "needs >=20 prior bars for that symbol",
    "day_ret": "needs the first bar of the day",
}

log = logging.getLogger("apriori")


# ----------------------------------------------------------------------------
# Logging / diagnostics plumbing
# ----------------------------------------------------------------------------
class DataError(Exception):
    """A problem with the input data that we can explain in plain English."""


def setup_logging(run_dir, verbose):
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)


class Diag:
    """Collects plain-English findings. level: ERROR > WARN > INFO."""

    def __init__(self):
        self.items = []

    def add(self, level, code, msg, fix=None):
        self.items.append({"level": level, "code": code, "message": msg, "fix": fix})
        text = f"[{code}] {msg}" + (f"\n          -> WHAT TO TRY: {fix}" if fix else "")
        {"ERROR": log.error, "WARN": log.warning}.get(level, log.info)(text)

    def status(self):
        lv = {i["level"] for i in self.items}
        return "FAILED" if "ERROR" in lv else ("WARNINGS" if "WARN" in lv else "OK")

    def write(self, path):
        lines = ["DIAGNOSTICS", "=" * 70]
        if not self.items:
            lines.append("Nothing to report.")
        for i in sorted(self.items, key=lambda x: {"ERROR": 0, "WARN": 1, "INFO": 2}[x["level"]]):
            lines.append(f"[{i['level']}] {i['code']}: {i['message']}")
            if i["fix"]:
                lines.append(f"    what to try: {i['fix']}")
            lines.append("")
        Path(path).write_text("\n".join(lines), encoding="utf-8")


@contextlib.contextmanager
def step(n, total, name):
    log.info(f"--- STEP {n}/{total}: {name} ---")
    t = time.time()
    try:
        yield
    except Exception:
        log.error(f"STEP {n}/{total} FAILED: {name}")
        raise
    log.info(f"STEP {n}/{total} OK: {name}  ({time.time() - t:.1f}s)")


def new_run_dir(base, prefix):
    d = Path(base) / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}"
    (d / "charts").mkdir(parents=True, exist_ok=True)
    return d


def finish(run_dir, diag, t0, extra, ok_msg):
    status = diag.status()
    diag.write(run_dir / "diagnostics.txt")
    summary = {"status": status, "runtime_sec": round(time.time() - t0, 1),
               "diagnostics": diag.items, **extra}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    files = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file())
    log.info("Output folder: %s", run_dir.resolve())
    for f in files:
        log.info("   - %s", f)
    n_err = sum(i["level"] == "ERROR" for i in diag.items)
    n_warn = sum(i["level"] == "WARN" for i in diag.items)
    log.info("===== RUN COMPLETE | status: %s | %d error(s), %d warning(s) | %.1fs | %s =====",
             status, n_err, n_warn, time.time() - t0, ok_msg)
    return status


# ----------------------------------------------------------------------------
# Data loading + sanity checks
# ----------------------------------------------------------------------------
def load_data(db_path, diag):
    if not os.path.exists(db_path):
        raise DataError(f"Database file not found: {db_path}. Check the --db path.")
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view')")]
        if "model_data" not in tables:
            raise DataError(f"Table 'model_data' not found. Tables in this DB: {tables}")
        df = pd.read_sql("SELECT * FROM model_data", con)
    finally:
        con.close()
    log.info("Loaded %s rows from model_data", f"{len(df):,}")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise DataError(f"Missing columns {missing}. Columns found: {list(df.columns)}")
    if df.empty:
        raise DataError("model_data table is empty.")

    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce")
    df["future_time"] = pd.to_datetime(df["future_time"], utc=True, errors="coerce")
    bad_ts = int(df["ts_utc"].isna().sum())
    if bad_ts:
        diag.add("WARN", "BAD_TIMESTAMPS", f"{bad_ts} rows have unreadable ts_utc and were dropped.")
        df = df.dropna(subset=["ts_utc"])

    nan_counts = df[REQUIRED_COLS].isna().sum()
    nan_counts = nan_counts[nan_counts > 0]
    if len(nan_counts):
        diag.add("WARN", "MISSING_VALUES",
                 f"Missing values in raw columns: {nan_counts.to_dict()}. Rows with a missing "
                 "target are dropped; missing features simply produce no items.")
    dups = int(df.duplicated(["symbol", "ts_utc"]).sum())
    if dups:
        diag.add("WARN", "DUPLICATE_BARS", f"{dups} duplicate (symbol, timestamp) rows; keeping the first.")
        df = df.drop_duplicates(["symbol", "ts_utc"])

    per_sym = df["symbol"].value_counts()
    log.info("Rows per symbol: %s", per_sym.to_dict())
    thin = per_sym[per_sym < 1000]
    if len(thin):
        diag.add("WARN", "THIN_SYMBOLS",
                 f"Very little data for {thin.to_dict()}. Rules involving these symbols are "
                 "mostly noise and cross-symbol features lose coverage.",
                 "Collect more history for these symbols or drop them.")
    log.info("Date range: %s -> %s", df.ts_utc.min(), df.ts_utc.max())

    mean_abs = df["future_return_pct"].abs().mean()
    if mean_abs <= COST_PCT:
        diag.add("WARN", "COSTS_EXCEED_MOVES",
                 f"Average absolute 30-min move is {mean_abs:.3f}% but COST_PCT is {COST_PCT}%. "
                 "Almost every trade would lose to costs.",
                 "Lower --cost if it is unrealistic, or use a longer horizon / bigger moves.")
    return df.sort_values(["symbol", "ts_utc"]).reset_index(drop=True)


def build_features(df):
    """Uses only data at/before each bar's timestamp (no look-ahead)."""
    df = df.copy()
    g = df.groupby("symbol", group_keys=False)
    df["rel_volume"] = df["volume"] / g["volume"].transform(
        lambda s: s.rolling(78, min_periods=20).median())

    df["date"] = df["ts_utc"].dt.tz_convert("America/New_York").dt.date
    first_close = df.groupby(["symbol", "date"])["current_close"].transform("first")
    df["day_ret"] = (df["current_close"] / first_close - 1) * 100

    parts = []
    for _, s in df.groupby("symbol"):
        s = s.sort_values("ts_utc")
        past = s[["ts_utc", "current_close"]].rename(
            columns={"ts_utc": "t_past", "current_close": "close_past"})
        s = s.assign(t_target=s["ts_utc"] - pd.Timedelta(hours=1))
        m = pd.merge_asof(s.sort_values("t_target"), past, left_on="t_target",
                          right_on="t_past", direction="backward",
                          tolerance=pd.Timedelta(minutes=10))
        m["mom_1h"] = (m["current_close"] / m["close_past"] - 1) * 100
        parts.append(m.drop(columns=["t_target", "t_past", "close_past"]))
    df = pd.concat(parts).sort_values(["symbol", "ts_utc"]).reset_index(drop=True)

    ts_grp = df.groupby("ts_utc")["day_ret"]
    n = ts_grp.transform("count")
    mean_all = ts_grp.transform("mean")
    df["mkt_day_ret"] = mean_all.where(n >= 2)
    others_mean = (mean_all * n - df["day_ret"]) / (n - 1)
    df["rel_strength"] = (df["day_ret"] - others_mean).where(n >= 2)

    ny = df["ts_utc"].dt.tz_convert("America/New_York")
    mins = ny.dt.hour * 60 + ny.dt.minute
    df["tod"] = np.select([mins < 11 * 60, mins >= 15 * 60], ["open", "close"], "mid")
    return df


def check_features(df, diag):
    for f in NUMERIC_FEATURES:
        pct = df[f].isna().mean() * 100
        log.info("   feature %-18s %5.1f%% missing", f, pct)
        if pct > 30:
            diag.add("WARN", "FEATURE_MOSTLY_MISSING",
                     f"Feature '{f}' is missing for {pct:.0f}% of bars "
                     f"({FEATURE_HELP.get(f, 'see build_features')}). Rules using it can only fire on the rest.")


# ----------------------------------------------------------------------------
# Discretization
# ----------------------------------------------------------------------------
def fit_bins(train):
    edges = {}
    for f in NUMERIC_FEATURES:
        q = np.unique(train[f].dropna().quantile(np.linspace(0, 1, N_BINS + 1)).values)
        edges[f] = q[1:-1].tolist()
    return edges


def to_items(df, edges):
    items = {}
    for f, e in edges.items():
        idx = np.full(len(df), -1)
        vals = df[f].values
        ok = ~np.isnan(vals)
        idx[ok] = np.digitize(vals[ok], e)
        for b in range(len(e) + 1):
            items[f"{f}=Q{b + 1}of{len(e) + 1}"] = idx == b
    for t in ["open", "mid", "close"]:
        items[f"tod={t}"] = (df["tod"] == t).values
    if USE_SYMBOL_ITEMS:
        for s in sorted(df["symbol"].unique()):
            items[f"sym={s}"] = (df["symbol"] == s).values
    return pd.DataFrame(items, index=df.index)


def add_targets(items, df):
    items = items.copy()
    items["TARGET_UP"] = (df["future_return_pct"] > MOVE_THRESHOLD).values
    items["TARGET_DOWN"] = (df["future_return_pct"] < -MOVE_THRESHOLD).values
    return items


# ----------------------------------------------------------------------------
# Rule mining with a "funnel" so we can say exactly where rules were lost
# ----------------------------------------------------------------------------
def mine_rules(train_items, diag):
    n = len(train_items)
    funnel = []

    up, down = train_items.TARGET_UP.mean(), train_items.TARGET_DOWN.mean()
    log.info("Train base rates: UP %.1f%%  DOWN %.1f%%", up * 100, down * 100)
    for nm, v in (("UP", up), ("DOWN", down)):
        if v < 0.05:
            diag.add("WARN", "TARGET_TOO_RARE",
                     f"Only {v:.1%} of train bars are labeled {nm}. Rules need enough positives.",
                     f"Lower --move-threshold (now {MOVE_THRESHOLD}%).")

    freq = apriori(train_items, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
    funnel.append({"stage": "frequent itemsets", "count": len(freq),
                   "note": f"min_support={MIN_SUPPORT}"})
    log.info("Apriori found %s frequent itemsets", f"{len(freq):,}")
    if freq.empty:
        diag.add("ERROR", "NO_FREQUENT_ITEMSETS",
                 f"No itemset appeared in >= {MIN_SUPPORT:.2%} of {n:,} train bars.",
                 "Lower --min-support, use fewer bins, or add more data.")
        return [], funnel

    allr = association_rules(freq, metric="lift", min_threshold=0.0)
    tgt = allr["consequents"].apply(lambda c: next(iter(c)) if len(c) == 1 else None)
    r = allr[tgt.isin(["TARGET_UP", "TARGET_DOWN"])].copy()
    r["target"] = tgt[r.index]
    r = r[~r["antecedents"].apply(lambda a: any(x.startswith("TARGET") for x in a))]
    r["ant_count"] = r["antecedent support"] * n
    funnel.append({"stage": "rules that predict UP/DOWN", "count": len(r), "note": ""})

    def gate(r, mask, stage, note, metric_desc, best):
        before = len(r)
        r = r[mask(r)]
        funnel.append({"stage": stage, "count": len(r), "note": note})
        log.info("   %-34s %6d -> %6d   (best seen: %s)", stage, before, len(r), best)
        return r

    if r.empty:
        diag.add("ERROR", "NO_TARGET_RULES",
                 "Apriori produced itemsets but no rule has UP/DOWN as its outcome.",
                 "Lower --min-support or --move-threshold.")
        return [], funnel

    best = f"{r.lift.max():.2f}"
    r = gate(r, lambda x: x.lift >= MIN_LIFT, f"lift >= {MIN_LIFT}", "", "lift", f"max lift {best}")
    if r.empty:
        diag.add("ERROR", "NO_RULE_PASSED_LIFT",
                 f"No rule beat the base rate by lift >= {MIN_LIFT} (best lift seen was {best}). "
                 "That means no feature combination predicts UP/DOWN better than chance.",
                 f"Lower --min-lift (e.g. 1.05), or add more informative features/data.")
        return [], funnel
    best = f"{r.confidence.max():.2f}"
    r = gate(r, lambda x: x.confidence >= MIN_CONFIDENCE, f"confidence >= {MIN_CONFIDENCE}", "",
             "confidence", f"max conf {best}")
    if r.empty:
        diag.add("ERROR", "NO_RULE_PASSED_CONFIDENCE",
                 f"Rules passed lift, but none had confidence >= {MIN_CONFIDENCE} (best {best}).",
                 "Lower --min-confidence.")
        return [], funnel
    best = f"{r.ant_count.max():.0f}"
    r = gate(r, lambda x: x.ant_count >= MIN_RULE_COUNT, f"matches >= {MIN_RULE_COUNT} train bars", "",
             "count", f"max matches {best}")
    if r.empty:
        diag.add("ERROR", "NO_RULE_PASSED_COUNT",
                 f"Remaining rules match fewer than {MIN_RULE_COUNT} train bars (most common: {best}). "
                 "Too rare to trust.",
                 "Lower MIN_RULE_COUNT or raise data volume.")
        return [], funnel

    rules = [{"antecedent": sorted(row.antecedents),
              "side": "long" if row.target == "TARGET_UP" else "short",
              "train_confidence": float(row.confidence), "train_lift": float(row.lift)}
             for row in r.itertuples()]
    return rules, funnel


def rule_mask(items, antecedent):
    m = np.ones(len(items), dtype=bool)
    for a in antecedent:
        if a not in items.columns:
            return np.zeros(len(items), dtype=bool)
        m &= items[a].values
    return m


def eval_rules(rules, items, df, label):
    out = []
    for r in rules:
        m = rule_mask(items, r["antecedent"])
        n = int(m.sum())
        if n == 0:
            continue
        ret = df.loc[m, "future_return_pct"].values
        ret = ret if r["side"] == "long" else -ret
        net = ret - COST_PCT
        r2 = dict(r)
        r2[f"{label}_count"] = n
        r2[f"{label}_mean_net"] = float(net.mean())
        r2[f"{label}_win"] = float((net > 0).mean())
        out.append(r2)
    return out


def validate_rules(rules, valid_items, valid_df, funnel, diag):
    scored = eval_rules(rules, valid_items, valid_df, "valid")
    never = len(rules) - len(scored)
    if never:
        log.info("   %d rule(s) never fired in the validation period", never)
    s1 = [r for r in scored if r["valid_count"] >= MIN_VALID_COUNT]
    funnel.append({"stage": f"fires >= {MIN_VALID_COUNT}x in validation", "count": len(s1), "note": ""})
    log.info("   %-34s %6d -> %6d", "fires often enough in validation", len(rules), len(s1))
    s2 = [r for r in s1 if r["valid_mean_net"] > 0]
    funnel.append({"stage": "profitable after costs in validation", "count": len(s2), "note": ""})
    log.info("   %-34s %6d -> %6d", "profitable after costs in validation", len(s1), len(s2))
    if not s1:
        diag.add("ERROR", "RULES_DID_NOT_FIRE_IN_VALIDATION",
                 f"{len(rules)} rules were mined, but none fired >= {MIN_VALID_COUNT} times in the "
                 "validation period. The market behaved differently from training (regime change) "
                 "or the validation slice is too small.",
                 "Add more data, or lower MIN_VALID_COUNT.")
    elif not s2:
        best = max(r["valid_mean_net"] for r in s1)
        diag.add("ERROR", "NO_RULE_PROFITABLE_IN_VALIDATION",
                 f"{len(s1)} rules fired in validation but none made money after {COST_PCT}% costs "
                 f"(best average {best:+.3f}%). Patterns from training did not carry forward.",
                 "Lower --cost if unrealistic; otherwise the features likely carry no edge.")
    return s2


# ----------------------------------------------------------------------------
# Scoring / backtest
# ----------------------------------------------------------------------------
def score_bars(rules, items):
    n = len(items)
    long_s, short_s = np.zeros(n), np.zeros(n)
    for r in rules:
        m = rule_mask(items, r["antecedent"])
        s = r["train_confidence"] * max(r.get("valid_mean_net", 0), 0.001)
        tgt = long_s if r["side"] == "long" else short_s
        tgt[m] = np.maximum(tgt[m], s)
    return long_s, short_s


def choose_trades(df, long_s, short_s, top_k=None):
    top_k = top_k or TOP_K
    d = df[["symbol", "ts_utc", "future_return_pct"]].copy()
    d["long_s"], d["short_s"] = long_s, short_s
    d["side"] = np.where(d.long_s > d.short_s, "long",
                         np.where(d.short_s > d.long_s, "short", "none"))
    d["score"] = np.maximum(d.long_s, d.short_s)
    d = d[(d.side != "none") & (d.score > 0)]
    d = d.sort_values(["ts_utc", "score"], ascending=[True, False]).groupby("ts_utc").head(top_k)
    sign = np.where(d.side == "long", 1.0, -1.0)
    d["net_ret"] = sign * d["future_return_pct"] - COST_PCT
    return d


def trade_stats(t):
    if t is None or len(t) == 0:
        return {"trades": 0}
    return {"trades": int(len(t)), "win_rate": float((t.net_ret > 0).mean()),
            "avg_net_pct": float(t.net_ret.mean()), "sum_net_pct": float(t.net_ret.sum())}


def explain_trading(name, n_rules, df, long_s, short_s, trades, diag):
    """Say exactly why there were (or weren't) trades in this slice."""
    n = len(df)
    ml, ms = int((long_s > 0).sum()), int((short_s > 0).sum())
    both = int(((long_s > 0) & (short_s > 0)).sum())
    log.info("%s: %d bars | bars matching a long rule: %d | short rule: %d | both: %d | "
             "trades taken (top-%d per timestamp): %d",
             name, n, ml, ms, both, TOP_K, len(trades))
    if n_rules == 0:
        diag.add("ERROR", f"NO_TRADES_{name}",
                 f"No trades in {name}: the model has 0 rules (see the rule funnel above for where "
                 "they were lost).")
    elif ml + ms == 0:
        diag.add("ERROR", f"NO_TRADES_{name}",
                 f"No trades in {name}: {n_rules} rules exist but none matched any of the {n:,} bars. "
                 "Market conditions in this period never looked like the training patterns.",
                 "Retrain on more recent data or use looser rules.")
    elif len(trades) == 0:
        diag.add("ERROR", f"NO_TRADES_{name}",
                 f"No trades in {name}: rules matched but long/short scores tied, so no side was chosen.")
    elif len(trades) < 30:
        diag.add("WARN", f"FEW_TRADES_{name}",
                 f"Only {len(trades)} trades in {name}; results are statistically meaningless.")
    if both > 0.2 * max(ml + ms, 1):
        diag.add("INFO", f"CONFLICTING_RULES_{name}",
                 f"{both} bars matched both long and short rules; the higher-scoring side was used.")


# ----------------------------------------------------------------------------
# Charts (each wrapped so a chart failure never kills the run)
# ----------------------------------------------------------------------------
def _empty(ax, msg):
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12, transform=ax.transAxes, wrap=True)
    ax.set_xticks([]); ax.set_yticks([])


def chart_funnel(funnel, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if not funnel:
        _empty(ax, "No funnel data")
    else:
        labels = [f["stage"] for f in funnel][::-1]
        counts = [f["count"] for f in funnel][::-1]
        ax.barh(labels, counts, color="#4C78A8")
        mx = max(counts) if max(counts) > 0 else 1
        for i, c in enumerate(counts):
            ax.text(c + mx * 0.01, i, f"{c:,}", va="center")
        ax.set_xscale("symlog")
        ax.set_title("Rule funnel: where candidate rules were lost")
        ax.set_xlabel("number of rules / itemsets (log scale)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def chart_equity(trades, name, path):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    if trades is None or trades.empty:
        _empty(ax, f"No {name} trades were taken.\nSee diagnostics.txt for why.")
    else:
        t = trades.sort_values("ts_utc")
        for sym, s in t.groupby("symbol"):
            ax.plot(s.ts_utc, s.net_ret.cumsum(), lw=0.9, alpha=0.7, label=sym)
        ax.plot(t.ts_utc, t.net_ret.cumsum(), "k", lw=2, label="ALL")
        ax.axhline(0, color="gray", lw=0.8)
        ax.legend(ncol=3, fontsize=8)
        ax.set_title(f"Cumulative net return, {name} trades (sum of per-trade %, trades overlap)")
        ax.set_ylabel("cumulative net %")
        fig.autofmt_xdate()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def chart_trade_dist(trades, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if trades is None or trades.empty:
        for a in axes:
            _empty(a, "No trades")
    else:
        axes[0].hist(trades.net_ret, bins=50, color="#4C78A8")
        axes[0].axvline(0, color="k", lw=1)
        axes[0].axvline(trades.net_ret.mean(), color="red", ls="--",
                        label=f"mean {trades.net_ret.mean():+.3f}%")
        axes[0].legend(); axes[0].set_title("Net return per trade (test)")
        axes[0].set_xlabel("%")
        g = trades.groupby(["symbol", "side"])["net_ret"].agg(["mean", "count"]).reset_index()
        lbl = g.symbol + " " + g.side + "\n(n=" + g["count"].astype(str) + ")"
        axes[1].bar(lbl, g["mean"], color=np.where(g["mean"] >= 0, "#54A24B", "#E45756"))
        axes[1].axhline(0, color="k", lw=0.8)
        axes[1].set_title("Avg net return by symbol/side (test)")
        axes[1].tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def chart_rule_stability(rules_with_test, path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    pts = [r for r in rules_with_test if r.get("test_count", 0) >= 10]
    if not pts:
        _empty(ax, "No surviving rules fired in test period")
    else:
        for side, c in (("long", "#54A24B"), ("short", "#E45756")):
            p = [r for r in pts if r["side"] == side]
            ax.scatter([r["valid_mean_net"] for r in p], [r["test_mean_net"] for r in p],
                       s=[8 + r["test_count"] / 4 for r in p], c=c, alpha=0.6, label=side)
        lim = max(abs(r["valid_mean_net"]) for r in pts) * 1.1
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect carry-over")
        ax.axhline(0, color="gray"); ax.axvline(0, color="gray")
        ax.set_xlabel("validation avg net % per trade")
        ax.set_ylabel("test avg net % per trade")
        ax.set_title("Do rules keep working on unseen data?\n(dots below the dashed line = overfit)")
        ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def chart_feature_bins(train, edges, path):
    feats = list(edges)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    axes = axes.ravel()
    for ax, f in zip(axes, feats):
        v = train[f].values
        ok = ~np.isnan(v)
        b = np.digitize(v[ok], edges[f])
        y = train["future_return_pct"].values[ok]
        means = [y[b == k].mean() if (b == k).any() else 0 for k in range(len(edges[f]) + 1)]
        errs = [y[b == k].std() / np.sqrt(max((b == k).sum(), 1)) if (b == k).any() else 0
                for k in range(len(edges[f]) + 1)]
        ax.bar([f"Q{k + 1}" for k in range(len(means))], means, yerr=errs, capsize=3, color="#4C78A8")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f, fontsize=9)
    for ax in axes[len(feats):]:
        ax.axis("off")
    fig.suptitle("Avg next-30-min return by feature bin (train). Flat bars within error = no signal.")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def safe_chart(diag, fn, *a):
    try:
        fn(*a)
        log.info("   chart saved: %s", Path(a[-1]).name)
    except Exception as e:
        plt.close("all")
        diag.add("WARN", "CHART_FAILED", f"Could not draw {Path(a[-1]).name}: {e}")


# ----------------------------------------------------------------------------
# TRAIN
# ----------------------------------------------------------------------------
def cmd_train(args, run_dir, diag, extra):
    T = 7
    with step(1, T, "Load database and check data"):
        df = load_data(args.db, diag)
    with step(2, T, "Build features"):
        df = build_features(df)
        check_features(df, diag)
        df = df.dropna(subset=["future_return_pct"]).reset_index(drop=True)
    with step(3, T, "Split by time (train/valid/test) and discretize"):
        ts = np.sort(df["ts_utc"].unique())
        t1 = pd.Timestamp(ts[int(len(ts) * TRAIN_FRAC)])
        t2 = pd.Timestamp(ts[int(len(ts) * (TRAIN_FRAC + VALID_FRAC))])
        train = df[df.ts_utc < t1 - EMBARGO]
        valid = df[(df.ts_utc >= t1) & (df.ts_utc < t2 - EMBARGO)]
        test = df[df.ts_utc >= t2]
        for nm, d in (("train", train), ("valid", valid), ("test", test)):
            log.info("   %-5s %7s bars  %s -> %s", nm, f"{len(d):,}",
                     d.ts_utc.min().date() if len(d) else "-", d.ts_utc.max().date() if len(d) else "-")
            if len(d) < 500:
                diag.add("ERROR", f"{nm.upper()}_TOO_SMALL", f"{nm} slice has only {len(d)} bars.",
                         "Need more data.")
        if min(len(train), len(valid), len(test)) == 0:
            raise DataError("One of the time slices is empty; cannot continue.")
        edges = fit_bins(train)
        tr_items = add_targets(to_items(train, edges), train)
        va_items, te_items = to_items(valid, edges), to_items(test, edges)
    with step(4, T, "Mine association rules (Apriori)"):
        rules, funnel = mine_rules(tr_items, diag)
    with step(5, T, "Validate rules on the next slice of time"):
        if rules:
            rules = validate_rules(rules, va_items, valid, funnel, diag)
        log.info("Rules surviving all filters: %d", len(rules))
    with step(6, T, "Backtest on untouched test period"):
        te_l, te_s = score_bars(rules, te_items)
        test_trades = choose_trades(test, te_l, te_s)
        explain_trading("TEST", len(rules), test, te_l, te_s, test_trades, diag)
        tr_l, tr_s = score_bars(rules, to_items(train, edges))
        train_trades = choose_trades(train, tr_l, tr_s)
        st_test, st_train = trade_stats(test_trades), trade_stats(train_trades)
        log.info("TEST  stats : %s", st_test)
        log.info("TRAIN stats : %s", st_train)
        log.info("TEST baseline mean 30m return of ALL bars: %+.4f%%", test.future_return_pct.mean())

        rules_t = eval_rules(rules, te_items, test, "test")
        if rules_t and st_test["trades"] > 0:
            v = np.mean([r["valid_mean_net"] for r in rules_t])
            tt = np.mean([r["test_mean_net"] for r in rules_t if r["test_count"] >= 10] or [np.nan])
            log.info("Avg rule edge: validation %+.3f%%  ->  test %+.3f%%", v, tt)
            if st_test["avg_net_pct"] < 0:
                diag.add("WARN", "NO_EDGE_OUT_OF_SAMPLE",
                         f"Test trades averaged {st_test['avg_net_pct']:+.3f}% net per trade "
                         f"(win rate {st_test['win_rate']:.1%}). Rules looked good in validation "
                         f"({v:+.3f}%) but did not hold up: classic overfitting / no real signal.",
                         "Do not trade this. Add data/features, longer horizon, or walk-forward testing.")
            elif st_test["trades"] < 100:
                diag.add("INFO", "SMALL_SAMPLE", "Positive test result but under 100 trades; not reliable.")
    with step(7, T, "Save model, tables and charts"):
        model = {"edges": edges, "rules": rules,
                 "settings": {"move_threshold": MOVE_THRESHOLD, "cost_pct": COST_PCT,
                              "use_symbol_items": USE_SYMBOL_ITEMS, "top_k": TOP_K,
                              "trained_at": datetime.now().isoformat(timespec="seconds")}}
        (run_dir / "model.json").write_text(json.dumps(model, indent=2))
        if rules or not os.path.exists(args.model):
            Path(args.model).write_text(json.dumps(model, indent=2))
            log.info("Model saved -> %s (copy in run folder)", args.model)
        else:
            diag.add("WARN", "MODEL_NOT_OVERWRITTEN",
                     f"This run produced 0 rules, so your existing {args.model} was left untouched "
                     "(the empty model is only saved in the run folder).")
        if rules:
            pd.DataFrame(rules_t if rules_t else rules).assign(
                antecedent=lambda d: d.antecedent.apply(" & ".join)
            ).sort_values("valid_mean_net", ascending=False).to_csv(run_dir / "rules.csv", index=False)
        if len(test_trades):
            test_trades.to_csv(run_dir / "trades_test.csv", index=False)
        c = run_dir / "charts"
        safe_chart(diag, chart_funnel, funnel, c / "1_rule_funnel.png")
        safe_chart(diag, chart_equity, test_trades, "TEST", c / "2_equity_curve_test.png")
        safe_chart(diag, chart_trade_dist, test_trades, c / "3_trade_returns_test.png")
        safe_chart(diag, chart_rule_stability, rules_t, c / "4_rule_stability.png")
        safe_chart(diag, chart_feature_bins, train, edges, c / "5_feature_bins_train.png")

        log.info("Top rules (by validation net return):")
        for r in sorted(rules_t, key=lambda r: r["valid_mean_net"], reverse=True)[:8]:
            log.info("   [%-5s] conf=%.2f lift=%.2f valid=%+.3f%% test=%+.3f%% (n=%d)  IF %s",
                     r["side"], r["train_confidence"], r["train_lift"], r["valid_mean_net"],
                     r["test_mean_net"], r["test_count"], " & ".join(r["antecedent"]))

    extra.update({"funnel": funnel, "n_rules": len(rules), "train": st_train, "test": st_test,
                  "settings": model["settings"]})
    return f"{len(rules)} rules, {st_test['trades']} test trades"


# ----------------------------------------------------------------------------
# SIGNALS: which stocks to trade now, and why not if none
# ----------------------------------------------------------------------------
def cmd_signals(args, run_dir, diag, extra):
    global USE_SYMBOL_ITEMS
    T = 4
    with step(1, T, "Load model"):
        if not os.path.exists(args.model):
            raise DataError(f"Model file not found: {args.model}. Run the 'train' command first.")
        model = json.loads(Path(args.model).read_text())
        USE_SYMBOL_ITEMS = model["settings"].get("use_symbol_items", False)
        rules = model["rules"]
        log.info("Model has %d rules (trained %s)", len(rules), model["settings"].get("trained_at"))
        if not rules:
            diag.add("ERROR", "MODEL_HAS_NO_RULES",
                     "The saved model contains 0 rules, so it can never produce a trade.",
                     "Re-run 'train' and read diagnostics.txt to see where the rules were lost.")
    with step(2, T, "Load data and build features"):
        df = build_features(load_data(args.db, diag))
        stamps = sorted(df["ts_utc"].unique())[-args.last:]
        cur = df[df.ts_utc.isin(stamps)].reset_index(drop=True)
        newest = pd.Timestamp(stamps[-1])
        age = (pd.Timestamp.now(tz="UTC") - newest).total_seconds() / 86400
        log.info("Newest bar in DB: %s (%.1f days old)", newest, age)
        if age > 3:
            diag.add("WARN", "STALE_DATA",
                     f"The newest data is {age:.0f} days old ({newest:%Y-%m-%d}). These signals describe "
                     "that old moment, not the market right now.",
                     "Append fresh bars to the database before asking for signals.")
    with step(3, T, "Score each stock"):
        items = to_items(cur, model["edges"])
        needed = {a for r in rules for a in r["antecedent"]}
        absent = needed - set(items.columns)
        if absent:
            diag.add("ERROR", "MODEL_DATA_MISMATCH",
                     f"Model uses items the new data can't produce: {sorted(absent)[:5]}...",
                     "Retrain with the same settings (e.g. symbol items).")
        l, s = score_bars(rules, items)
        cur["long_score"], cur["short_score"] = l, s
        cur["action"] = np.where(l > s, "BUY", np.where(s > l, "SHORT", "-"))
        lines = []
        for i, row in cur.iterrows():
            active = {c for c in items.columns if items.at[i, c]}
            miss = [f for f in NUMERIC_FEATURES if pd.isna(row[f])]
            ml = [r for r in rules if r["side"] == "long" and set(r["antecedent"]) <= active]
            ms = [r for r in rules if r["side"] == "short" and set(r["antecedent"]) <= active]
            head = f"{row.ts_utc:%Y-%m-%d %H:%M} {row.symbol:5} close={row.current_close:.2f} -> {row.action}"
            lines.append(head)
            if miss:
                lines.append("     features unavailable: " + ", ".join(
                    f"{m} ({FEATURE_HELP.get(m, 'n/a')})" for m in miss))
            if row.action == "-":
                if not rules:
                    why = "model has no rules"
                elif not ml and not ms:
                    best = max(rules, key=lambda r: (len(set(r["antecedent"]) & active) / len(r["antecedent"]),
                                                     r.get("valid_mean_net", 0)))
                    got = sorted(set(best["antecedent"]) & active)
                    lack = sorted(set(best["antecedent"]) - active)
                    why = (f"no rule matched. Closest rule ({best['side']}) matched {len(got)}/"
                           f"{len(best['antecedent'])} conditions; missing: {lack}")
                else:
                    why = "long and short rules tied"
                lines.append(f"     why no trade: {why}")
            else:
                best = max(ml if row.action == "BUY" else ms, key=lambda r: r["train_confidence"] * r["valid_mean_net"])
                lines.append(f"     because {len(ml)} long / {len(ms)} short rules matched; strongest: IF "
                             f"{' & '.join(best['antecedent'])} (valid edge {best['valid_mean_net']:+.3f}%)")
            log.debug("   active items: %s", sorted(active))
        for ln in lines:
            log.info(ln)
        (run_dir / "signals.txt").write_text("\n".join(lines), encoding="utf-8")
        cur[["ts_utc", "symbol", "current_close", "action", "long_score", "short_score"]].to_csv(
            run_dir / "signals.csv", index=False)
        if (cur.action == "-").all():
            diag.add("INFO", "NO_SIGNALS",
                     "No stock has an actionable signal at the selected timestamp(s). Per-stock reasons "
                     "are in signals.txt.")
    with step(4, T, "Chart"):
        def chart_signals(cur, path):
            fig, ax = plt.subplots(figsize=(9, 4.5))
            last = cur[cur.ts_utc == cur.ts_utc.max()]
            x = np.arange(len(last))
            ax.bar(x - 0.2, last.long_score, 0.4, label="long score", color="#54A24B")
            ax.bar(x + 0.2, last.short_score, 0.4, label="short score", color="#E45756")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{s}\n{a}" for s, a in zip(last.symbol, last.action)])
            ax.set_title(f"Signal scores at {last.ts_utc.max():%Y-%m-%d %H:%M} UTC")
            if (last.long_score + last.short_score).sum() == 0:
                ax.text(0.5, 0.5, "No rules matched any stock", ha="center", transform=ax.transAxes)
            ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
        safe_chart(diag, chart_signals, cur, run_dir / "charts" / "signals.png")
    extra["signals"] = cur[["symbol", "action"]].assign(ts=cur.ts_utc.astype(str)).to_dict("records")
    return f"{(cur.action != '-').sum()} actionable signal(s)"


# ----------------------------------------------------------------------------
def main():
    global MOVE_THRESHOLD, COST_PCT, MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, TOP_K
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "signals"):
        s = sub.add_parser(name)
        s.add_argument("--db", default="stock_model_data.db")
        s.add_argument("--model", default="apriori_model.json")
        s.add_argument("--outdir", default="run_output")
        s.add_argument("--verbose", action="store_true", help="show DEBUG detail on screen")
    t = sub.choices["train"]
    t.add_argument("--move-threshold", type=float)
    t.add_argument("--cost", type=float)
    t.add_argument("--min-support", type=float)
    t.add_argument("--min-confidence", type=float)
    t.add_argument("--min-lift", type=float)
    t.add_argument("--top-k", type=int)
    sub.choices["signals"].add_argument("--last", type=int, default=1, help="how many latest timestamps")
    args = p.parse_args()

    if args.cmd == "train":
        MOVE_THRESHOLD = args.move_threshold if args.move_threshold is not None else MOVE_THRESHOLD
        COST_PCT = args.cost if args.cost is not None else COST_PCT
        MIN_SUPPORT = args.min_support if args.min_support is not None else MIN_SUPPORT
        MIN_CONFIDENCE = args.min_confidence if args.min_confidence is not None else MIN_CONFIDENCE
        MIN_LIFT = args.min_lift if args.min_lift is not None else MIN_LIFT
        TOP_K = args.top_k if args.top_k is not None else TOP_K

    run_dir = new_run_dir(args.outdir, args.cmd)
    setup_logging(run_dir, args.verbose)
    diag, extra, t0 = Diag(), {"command": args.cmd, "args": vars(args)}, time.time()
    log.info("===== RUN START | command: %s | folder: %s =====", args.cmd, run_dir)
    try:
        msg = (cmd_train if args.cmd == "train" else cmd_signals)(args, run_dir, diag, extra)
    except DataError as e:
        diag.add("ERROR", "DATA_PROBLEM", str(e))
        msg = "stopped early (data problem)"
    except Exception as e:
        log.error("UNEXPECTED CRASH:\n%s", traceback.format_exc())
        diag.add("ERROR", "CRASH", f"{type(e).__name__}: {e}. Full traceback is in run.log.",
                 "Send run.log to whoever maintains the script.")
        msg = "crashed"
    status = finish(run_dir, diag, t0, extra, msg)
    sys.exit(1 if status == "FAILED" else 0)


if __name__ == "__main__":
    main()
