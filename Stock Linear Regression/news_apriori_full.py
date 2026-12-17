import sqlite3, re, os, time
import numpy as np
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

DB = "D:/MarketDatabase_20261204T165702867493Z/intraday_5m.sqlite"
LABELS = "all_news_labels.csv"
HORIZONS = (1, 5)
COST_BPS = 20            # round-trip cost per trade
MIN_TRAIN_ROWS = 500     # need this many past rows before the first test week
MIN_RULE_COUNT = 25      # a rule must appear at least this often in training
MIN_CONF, MIN_LIFT = 0.58, 1.15
N_SHUFFLES = 20
T_START = time.time()

# ------------------------------------------------------------ 1. labels
class Bars1m:
    def __init__(self, b):
        self.ts = b.ts.dt.tz_localize(None).values
        self.open = b.open.values
        self.day = b.day.values
        self.daily = b.groupby("day").close.last().to_dict()
    def entry(self, p):
        i = self.ts.searchsorted(p, side="right")
        if i >= len(self.ts) or self.ts[i] - p > np.timedelta64(4, "D"):
            return None
        return self.open[i], self.day[i]

def load_bars(con, sym, t0, t1):
    b = pd.read_sql("SELECT ts_utc, open, close, source_pri FROM bars_1m "
                    "WHERE symbol=? AND ts_utc>=? AND ts_utc<?", con, params=[sym, t0, t1])
    if b.empty:
        return None
    b["ts"] = pd.to_datetime(b.ts_utc, utc=True)
    b = b.sort_values(["ts", "source_pri"]).drop_duplicates("ts")
    et = b.ts.dt.tz_convert("America/New_York")
    b["tod"] = et.dt.hour * 60 + et.dt.minute
    b["day"] = et.dt.date
    b = b[(b.tod >= 570) & (b.tod < 960)]          # regular hours only
    return Bars1m(b) if len(b) else None

def load_news():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    raw = pd.read_sql("SELECT news_id, symbol, headline, publisher, published_at_utc FROM news_raw", con)
    con.close()
    print("raw rows in news_raw:", len(raw))
    raw = raw.drop_duplicates("news_id")
    raw["pub"] = pd.to_datetime(raw.published_at_utc, utc=True, errors="coerce")
    raw = raw.dropna(subset=["pub", "symbol", "headline"])
    print("raw rows by month:\n", raw.pub.dt.strftime("%Y-%m").value_counts().sort_index().to_string())
    raw["hl"] = raw.headline.str.lower().str.strip()
    raw = raw.drop_duplicates(["symbol", "hl"])    # same story from several feeds
    raw = raw[raw.symbol != "SPY"].reset_index(drop=True)
    raw["pub_naive"] = raw.pub.dt.tz_convert("UTC").dt.tz_localize(None)
    return raw

def build_labels(raw):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    f = lambda ts: ts.strftime("%Y-%m-%dT%H:%M:%S")
    t0, t1 = f(raw.pub.min() - pd.Timedelta(days=3)), f(raw.pub.max() + pd.Timedelta(days=14))
    print("loading SPY ...")
    spy = load_bars(con, "SPY", t0, t1)
    spy_days = sorted(spy.daily)
    spy_idx = {d: i for i, d in enumerate(spy_days)}
    out, fails, t_start = [], {"no_bars": 0, "no_entry": 0}, time.time()
    groups = list(raw.groupby("symbol"))
    for gi, (sym, g) in enumerate(groups):
        b = load_bars(con, sym, f(g.pub.min() - pd.Timedelta(days=3)), f(g.pub.max() + pd.Timedelta(days=14)))
        if b is None:
            fails["no_bars"] += len(g); continue
        for r in g.itertuples():
            p = r.pub_naive.to_datetime64()
            e, es = b.entry(p), spy.entry(p)
            if e is None or es is None or e[1] not in spy_idx:
                fails["no_entry"] += 1; continue
            rec = {"news_id": r.news_id, "symbol": sym, "published": r.pub}
            k = spy_idx[e[1]]
            for h in HORIZONS:
                if k + h >= len(spy_days): continue
                xd = spy_days[k + h]
                px, spx = b.daily.get(xd), spy.daily.get(xd)
                if px is None or spx is None: continue
                rec[f"excess_ret_{h}d"] = (px / e[0] - 1) - (spx / es[0] - 1)
            out.append(rec)
        if (gi + 1) % 10 == 0:
            print(f"  {gi+1}/{len(groups)} symbols | {len(out)} labeled | {time.time()-t_start:.0f}s")
    con.close()
    lab = pd.DataFrame(out)
    print("dropped:", fails, "| labeled:", len(lab), "of", len(raw))
    lab.to_csv(LABELS, index=False)
    return lab

raw = load_news()
print("headlines after de-duplication:", len(raw))
if os.path.exists(LABELS):
    lab = pd.read_csv(LABELS)
    print("using cached labels:", LABELS)
else:
    lab = build_labels(raw)
lab["published"] = pd.to_datetime(lab.published, utc=True)

# ------------------------------------------------------------ 2. keyword tags
TOPICS = {
    "earnings": r"earn|eps\b|revenue|quarter|results|guidance|outlook|profit",
    "analyst": r"upgrade|downgrade|price target|analyst|rating|initiat",
    "mna": r"acqui|merger|buyout|takeover|\bdeal\b",
    "legal_reg": r"lawsuit|probe|investigat|regulat|antitrust|settle|\bsec\b|fine\b",
    "product": r"launch|unveil|product|partnership|contract|\border\b",
    "capital": r"dividend|buyback|repurchase|offering|split|debt",
    "macro": r"\bfed\b|inflation|tariff|jobs|\bcpi\b|gdp|rate cut|rate hike",
}
POS = r"\b(beat|beats|surge|surges|soar|soars|jump|jumps|rall|record|upgrade|raises|boost|strong|gain|climb|outperform|approval|approves|wins)"
NEG = r"\b(miss|misses|plunge|tumble|slump|fall|falls|drop|drops|sink|downgrade|cuts|lawsuit|probe|weak|loss|recall|warns|layoff|selloff|sell-off|underperform|halt|slides|slips)"

top_pubs = raw.publisher.value_counts().head(6).index.tolist()
print("publisher tags:", top_pubs)

def tags(r):
    t = {f"topic={k}" for k, p in TOPICS.items() if re.search(p, r.hl)} or {"topic=other"}
    net = len(re.findall(POS, r.hl)) - len(re.findall(NEG, r.hl))
    t.add("sent=pos" if net > 0 else "sent=neg" if net < 0 else "sent=neutral")
    t.add(f"pub={r.publisher}" if r.publisher in top_pubs else "pub=other")
    et = r.pub.tz_convert("America/New_York")
    m = et.hour * 60 + et.minute
    if et.weekday() >= 5: t.add("when=weekend")
    elif m < 570: t.add("when=premarket")
    elif m < 630: t.add("when=open_hour")
    elif m < 900: t.add("when=midday")
    elif m < 960: t.add("when=close_hour")
    else: t.add("when=afterhours")
    return frozenset(t)

df = lab.merge(raw[["news_id", "hl", "publisher", "pub"]], on="news_id")
df["feats"] = df.apply(tags, axis=1)
df = df.sort_values("published").reset_index(drop=True)
print("rows with labels:", len(df), "|", str(df.published.min())[:10], "->", str(df.published.max())[:10])
print("1d labels:", df.excess_ret_1d.notna().sum(), "| 5d labels:", df.excess_ret_5d.notna().sum())
print("tag frequencies:\n", pd.Series([x for f in df.feats for x in f]).value_counts().head(20).to_string())

# ------------------------------------------------------------ 3. rule mining + walk-forward
def mine(feats, outcomes):
    baskets = [set(f) | {o} for f, o in zip(feats, outcomes)]
    te = TransactionEncoder()
    X = pd.DataFrame(te.fit(baskets).transform(baskets), columns=[str(c) for c in te.columns_])
    freq = apriori(X, min_support=max(MIN_RULE_COUNT / len(baskets), 0.005), use_colnames=True, max_len=3)
    if freq.empty:
        return []
    r = association_rules(freq, metric="lift", min_threshold=MIN_LIFT)
    r = r[r.consequents.apply(lambda s: len(s) == 1 and next(iter(s)).startswith("out_"))
          & r.antecedents.apply(lambda s: not any(x.startswith("out_") for x in s))
          & (r.confidence >= MIN_CONF)]
    return [(set(a), next(iter(c)), cf, lf) for a, c, cf, lf in
            zip(r.antecedents, r.consequents, r.confidence, r.lift)]

def prep(d, h, seed=None):
    d = d[d[f"excess_ret_{h}d"].notna()].sort_values("published").reset_index(drop=True)
    er = d[f"excess_ret_{h}d"].values.copy()
    if seed is not None:                                   # control: break news <-> outcome link
        er = np.random.default_rng(seed).permutation(er)
    y = np.where(er > 0, f"out_{h}d=up", f"out_{h}d=down")
    return d, er, y

def walk_forward(df, h, seed=None):
    d, er, y = prep(df, h, seed)
    pub = d.published.dt.tz_convert(None)
    wk_start = (pub.dt.normalize() - pd.to_timedelta(pub.dt.day_of_week, unit="D")).values
    feats = d.feats.values
    trades = []
    for w in sorted(set(wk_start)):
        start = pd.Timestamp(w).tz_localize("UTC")
        tr = np.where(d.published < start - pd.Timedelta(days=7))[0]     # 7-day gap avoids leakage
        te_idx = np.where(wk_start == w)[0]
        if len(tr) < MIN_TRAIN_ROWS or len(te_idx) == 0:
            continue
        rules = mine(feats[tr], y[tr])
        for i in te_idx:
            best = None
            for a, c, cf, lf in rules:
                if a <= feats[i] and (best is None or cf > best[2]):
                    best = (a, c, cf)
            if best:
                side = 1 if best[1].endswith("up") else -1
                trades.append({"period": str(start)[:10], "symbol": d.symbol[i], "side": side,
                               "net_bps": 1e4 * side * er[i] - COST_BPS})
    return pd.DataFrame(trades, columns=["period", "symbol", "side", "net_bps"])

def summarize(t, label):
    if t.empty:
        print(f"{label}: no trades"); return np.nan
    print(f"{label}: trades={len(t)} | win%={100*(t.net_bps>0).mean():.1f} | "
          f"avg net={t.net_bps.mean():.1f} bps | median={t.net_bps.median():.1f} bps | weeks={t.period.nunique()}")
    return t.net_bps.mean()

print("\n================ WALK-FORWARD RESULTS ================")
for h in HORIZONS:
    real = walk_forward(df, h)
    real_avg = summarize(real, f"REAL     {h}d")
    if not real.empty:
        print(real.groupby("period").net_bps.agg(["count", "mean"]).round(1).to_string())
        print("long trades avg:", round(real[real.side == 1].net_bps.mean(), 1),
              "bps | short trades avg:", round(real[real.side == -1].net_bps.mean(), 1), "bps")
    print(f"running {N_SHUFFLES} shuffled-label controls for {h}d ...")
    sh = np.array([walk_forward(df, h, seed=s).net_bps.mean() for s in range(N_SHUFFLES)])
    print(f"SHUFFLED {h}d: avg net = {np.nanmean(sh):.1f} bps (std {np.nanstd(sh):.1f})")
    if not np.isnan(real_avg):
        print(f"fraction of shuffles beating real: {np.nanmean(sh >= real_avg):.2f}")
        print("(a real edge needs the real result clearly above the shuffled ones, i.e. fraction near 0)")
    print()

# ------------------------------------------------------------ 4. final rules on all data
rows = []
for h in HORIZONS:
    d, er, y = prep(df, h)
    for a, c, cf, lf in mine(d.feats.values, y):
        n = sum(a <= f for f in d.feats.values)
        rows.append({"horizon": f"{h}d", "if": " & ".join(sorted(a)), "then": c,
                     "conf": round(cf, 2), "lift": round(lf, 2), "n": n})
final = pd.DataFrame(rows).sort_values("lift", ascending=False) if rows else pd.DataFrame()
final.to_csv("final_rules.csv", index=False)
print("rules mined on ALL data (in-sample, for reference only): saved final_rules.csv")
print(final.head(20).to_string(index=False) if len(final) else "none")
print(f"\ntotal runtime: {time.time()-T_START:.0f}s")