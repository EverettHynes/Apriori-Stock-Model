import sqlite3, re, os, time
import numpy as np
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

DB = "D:/MarketDatabase_20261204T165702867493Z/intraday_5m.sqlite"
LABELS_CSV = "news_labels_1m.csv"
HORIZONS = (1, 5)

def build_labels():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    enr = pd.read_sql("SELECT news_id, symbol_dummy FROM (SELECT news_id, news_id AS symbol_dummy FROM news_enriched)", con)
    raw = pd.read_sql("SELECT news_id, published_at_utc FROM news_raw", con).drop_duplicates("news_id")
    enr = enr[["news_id"]].merge(raw, on="news_id", how="left")
    enr["symbol"] = enr.news_id.str.split(":").str[0]
    enr["pub"] = pd.to_datetime(enr.published_at_utc, utc=True, errors="coerce")
    enr = enr.dropna(subset=["pub"])
    print("enriched items with publish time:", len(enr))

    syms = sorted(set(enr.symbol) | {"SPY"})
    t0 = (enr.pub.min() - pd.Timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%S")
    t1 = (enr.pub.max() + pd.Timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%S")
    print(f"loading 1m bars for {len(syms)} symbols, {t0} -> {t1} ...")
    start = time.time()
    ph = ",".join("?" * len(syms))
    bars = pd.read_sql(
        f"SELECT * FROM bars_1m WHERE symbol IN ({ph}) AND ts_utc >= ? AND ts_utc < ?",
        con, params=syms + [t0, t1])
    con.close()
    print(f"loaded {len(bars):,} bars in {time.time()-start:.0f}s | columns: {list(bars.columns)}")

    bars["ts"] = pd.to_datetime(bars.ts_utc, utc=True)
    sort_cols = ["symbol", "ts"] + (["source_pri"] if "source_pri" in bars.columns else [])
    bars = bars.sort_values(sort_cols).drop_duplicates(["symbol", "ts"])
    et = bars.ts.dt.tz_convert("America/New_York")
    tod = et.dt.hour * 60 + et.dt.minute
    keep = (tod >= 570) & (tod < 960)          # regular hours 9:30-16:00 ET
    bars, et = bars[keep].copy(), et[keep]
    bars["day"] = et.dt.date
    bars["tsn"] = bars.ts.dt.tz_localize(None)
    per_sym = bars.groupby("symbol").size()
    print(f"regular-hours 1m bars: {len(bars):,} | symbols with bars: {len(per_sym)} of {len(syms)}")

    groups = {s: d.reset_index(drop=True) for s, d in bars.groupby("symbol")}
    gts = {s: d.tsn.values for s, d in groups.items()}
    daily = bars.groupby(["symbol", "day"]).close.last().to_dict()
    spy_days = sorted(d for (s, d) in daily if s == "SPY")
    spy_idx = {d: i for i, d in enumerate(spy_days)}
    print("SPY trading days found:", len(spy_days))

    def entry(sym, pub):
        if sym not in groups: return None
        p = np.datetime64(pub.tz_convert("UTC").tz_localize(None))
        i = gts[sym].searchsorted(p, side="right")
        if i >= len(gts[sym]): return None
        row = groups[sym].iloc[i]
        if row.tsn - pd.Timestamp(p) > pd.Timedelta(days=4): return None
        return row.ts, row.open, row.day

    fails = {"no_symbol_bars": 0, "no_entry": 0, "entry_day_not_in_spy": 0, "no_exit_1d": 0, "no_exit_5d": 0}
    out = []
    for r in enr.itertuples():
        if r.symbol not in groups:
            fails["no_symbol_bars"] += 1; continue
        e, es = entry(r.symbol, r.pub), entry("SPY", r.pub)
        if e is None or es is None:
            fails["no_entry"] += 1; continue
        if e[2] not in spy_idx:
            fails["entry_day_not_in_spy"] += 1; continue
        rec = {"news_id": r.news_id, "symbol": r.symbol, "published": r.pub,
               "entry_ts": e[0], "entry_px": e[1]}
        k = spy_idx[e[2]]
        for h in HORIZONS:
            if k + h >= len(spy_days):
                fails[f"no_exit_{h}d"] += 1; continue
            xd = spy_days[k + h]
            px, spx = daily.get((r.symbol, xd)), daily.get(("SPY", xd))
            if px is None or spx is None:
                fails[f"no_exit_{h}d"] += 1; continue
            ret, sret = px / e[1] - 1, spx / es[1] - 1
            rec[f"ret_{h}d"], rec[f"excess_ret_{h}d"] = ret, ret - sret
            rec[f"label_excess_up_{h}d"] = int(ret - sret > 0)
        out.append(rec)
    lab = pd.DataFrame(out)
    for h in HORIZONS:
        for c in (f"excess_ret_{h}d", f"label_excess_up_{h}d"):
            if c not in lab.columns: lab[c] = np.nan
    print("drop reasons:", fails)
    print(f"labeled {len(lab)} of {len(enr)} items | with 1d: {lab.excess_ret_1d.notna().sum()} | with 5d: {lab.excess_ret_5d.notna().sum()}")
    lab.to_csv(LABELS_CSV, index=False)
    return lab

lab = pd.read_csv(LABELS_CSV, parse_dates=["published"]) if os.path.exists(LABELS_CSV) else build_labels()

# ---------------- join with enrichment, build baskets ----------------
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
enr = pd.read_sql("SELECT * FROM news_enriched", con)
con.close()
df = enr.merge(lab, on="news_id", how="inner")
df = df[df.symbol != "SPY"]
df = df[df.excess_ret_1d.notna()].sort_values("published").reset_index(drop=True)
print("\nusable rows:", len(df), "| 5d labels available:", df.excess_ret_5d.notna().sum(),
      "| range:", str(df.published.min())[:10], "->", str(df.published.max())[:10])
if len(df) < 50:
    raise SystemExit("Too few rows. Paste everything above.")

TOPICS = {
    "earnings": r"earn|eps|revenue|quarter|results|guidance|outlook",
    "analyst": r"upgrade|downgrade|price target|analyst|rating",
    "mna": r"acqui|merger|buyout|takeover|deal",
    "legal_reg": r"lawsuit|probe|investigat|regulat|antitrust|settle|\bsec\b",
    "product": r"launch|product|partnership|contract",
    "capital": r"dividend|buyback|repurchase|offering|split",
    "macro": r"\bfed\b|rate|inflation|tariff|jobs|cpi|gdp",
}

def basket(r):
    txt = " ".join(str(r[c]) for c in ["topic_primary", "summary_1s", "why_it_matters"]).lower()
    t = [f"topic={k}" for k, p in TOPICS.items() if re.search(p, txt)] or ["topic=other"]
    s = pd.to_numeric(r["sentiment"], errors="coerce")
    t.append("sent=na" if pd.isna(s) else "sent=neg" if s < -0.2 else "sent=pos" if s > 0.2 else "sent=neutral")
    sd = str(r["surprise_direction"]).lower()
    t.append("surprise=pos" if "pos" in sd else "surprise=neg" if "neg" in sd else "surprise=none")
    ts = str(r["time_sensitivity"]).lower().strip()
    t.append(f"timesens={ts if ts in ('low', 'medium', 'high') else 'unk'}")
    c = pd.to_numeric(r["confidence"], errors="coerce")
    t.append("conf=high" if c >= 0.7 else "conf=low")
    rf = str(r["risk_flags"]).lower()
    if "volat" in rf: t.append("risk=volatility")
    if re.search(r"regul|legal", rf): t.append("risk=legal")
    for h in ["1d", "5d"]:
        v = r[f"label_excess_up_{h}"]
        if pd.notna(v):
            t.append(f"out_{h}=up" if v == 1 else f"out_{h}=down")
    return set(t)

df["basket"] = df.apply(basket, axis=1)
for col in ["sentiment", "surprise_direction", "time_sensitivity"]:
    print(f"\n{col} values:\n", df[col].astype(str).str.lower().value_counts().head(6).to_string())
print("\nbase rate excess-up 1d:", round(df.label_excess_up_1d.mean(), 2),
      "| 5d:", round(df.label_excess_up_5d.mean(), 2))

# ---------------- mine on oldest 70%, test on newest 30% ----------------
cut = int(len(df) * 0.7)
train, test = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
print(f"\ntrain: {len(train)} rows | test: {len(test)} rows")

te = TransactionEncoder()
X = pd.DataFrame(te.fit(list(train.basket)).transform(list(train.basket)), columns=te.columns_)
freq = apriori(X, min_support=max(0.03, 8 / len(train)), use_colnames=True, max_len=3)
rules = association_rules(freq, metric="lift", min_threshold=1.1)
rules = rules[
    rules.consequents.apply(lambda s: len(s) == 1 and next(iter(s)).startswith("out_"))
    & rules.antecedents.apply(lambda s: not any(x.startswith("out_") for x in s))
    & (rules.confidence >= 0.6)
]
print("candidate rules from train:", len(rules))

test_sets = list(test.basket)
rows = []
for _, ru in rules.iterrows():
    a, c = set(ru.antecedents), next(iter(ru.consequents))
    h, side = re.match(r"out_(\w+)=(up|down)", c).groups()
    has = test[f"excess_ret_{h}"].notna().values
    m = np.array([a <= b for b in test_sets]) & has
    n = int(m.sum())
    if n == 0: continue
    hit = np.mean([c in test_sets[i] for i in np.where(m)[0]])
    base = np.mean([c in test_sets[i] for i in np.where(has)[0]])
    sign = 1 if side == "up" else -1
    rows.append({"if": " & ".join(sorted(a)), "then": c,
                 "train_conf": round(ru.confidence, 2), "train_lift": round(ru.lift, 2),
                 "test_n": n, "test_hit": round(hit, 2), "test_base": round(base, 2),
                 "test_avg_ret_%": round(100 * (sign * test.loc[m, f"excess_ret_{h}"]).mean(), 2)})

res = pd.DataFrame(rows).sort_values("train_lift", ascending=False) if rows else pd.DataFrame()
print("\n=== rules tested on unseen data ===")
print(res.head(25).to_string(index=False) if len(res) else "no rules matched the test set")
res.to_csv("rules_eval.csv", index=False)