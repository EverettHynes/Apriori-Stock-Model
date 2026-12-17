import time
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori

CSV = "daily_bars.csv"
COST_BPS = 10          # round-trip cost per trade (stock leg + SPY hedge)
N_SHUFFLES = 8         # lower to 3 for a faster first pass
MIN_COUNT = 400        # a rule must match at least this many training rows
MIN_CONF, MIN_LIFT = 0.54, 1.04
MAX_LEN = 4            # lower to 3 if it runs too slowly
ETFS = {"SPY", "QQQ", "IWM", "XLF", "SOXL", "IBIT"}   # not traded; SPY is the benchmark
YEARS = range(2021, 2027)
T0 = time.time()

# ------------------------------------------------------------------ features
d = pd.read_csv(CSV, parse_dates=["date"])
d = d.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
first_date = d.groupby("symbol").date.min()

def build(g):
    g = g.copy()
    c, o, h, l, v = g.close, g.open, g.high, g.low, g.volume
    ret = c.pct_change()
    sig = ret.rolling(20).std().shift(1)                  # past-only volatility
    rg = h - l
    g["ret"], g["sig"] = ret, sig
    g["gap_z"] = (o / c.shift(1) - 1) / sig
    g["ret_z"] = ret / sig
    g["vol_ratio"] = v / v.rolling(20).mean().shift(1)
    g["rng_ratio"] = rg / rg.rolling(20).mean().shift(1)
    g["hi20"] = c > c.rolling(20).max().shift(1)
    g["lo20"] = c < c.rolling(20).min().shift(1)
    g["tr5_z"] = (c / c.shift(5) - 1) / (sig * np.sqrt(5))
    g["tr20_z"] = (c / c.shift(20) - 1) / (sig * np.sqrt(20))
    g["ma50_gap"] = c / c.rolling(50).mean() - 1
    g["ma200_gap"] = c / c.rolling(200).mean() - 1
    g["cloc"] = (c - l) / rg.where(rg > 0)
    ev = (g.gap_z.abs() > 3) & (g.vol_ratio > 2.5)        # earnings-style event
    ev_up, ev_dn = ev & (g.gap_z > 0), ev & (g.gap_z < 0)
    g["ev_up"], g["ev_dn"] = ev_up, ev_dn
    g["post_up"] = ev_up.shift(1, fill_value=False) | ev_up.shift(2, fill_value=False) | ev_up.shift(3, fill_value=False)
    g["post_dn"] = ev_dn.shift(1, fill_value=False) | ev_dn.shift(2, fill_value=False) | ev_dn.shift(3, fill_value=False)
    g["o1"], g["c1"], g["c5"] = o.shift(-1), c.shift(-1), c.shift(-5)    # outcome prices (future)
    jump = (ret.abs() > 0.35).astype(int)                 # splits / bad bars
    back = jump.rolling(51, min_periods=1).sum() > 0      # contaminates lookbacks
    fwd = sum(jump.shift(-k, fill_value=0) for k in range(1, 6)) > 0
    g["bad"] = back | fwd
    thin = g.nbars < 100
    g["thin_t"] = thin
    g["thin_fwd"] = thin.shift(-1, fill_value=False) | thin.shift(-5, fill_value=False)
    return g

D = pd.concat([build(g) for _, g in d.groupby("symbol")], ignore_index=True)
sp = D[D.symbol == "SPY"][["date", "ret", "ret_z", "o1", "c1", "c5", "ma200_gap"]]
sp = sp.rename(columns={c: "spy_" + c for c in sp.columns if c != "date"})
D = D.merge(sp, on="date", how="left")
D = D[~D.symbol.isin(ETFS)].replace([np.inf, -np.inf], np.nan)
D = D.dropna(subset=["gap_z", "ret_z", "vol_ratio", "rng_ratio", "tr5_z", "tr20_z", "ma50_gap", "spy_ret_z"])
D = D[~D.thin_t].reset_index(drop=True)
D["year"] = D.date.dt.year
D["er1"] = (D.c1 / D.o1 - 1) - (D.spy_c1 / D.spy_o1 - 1)    # excess return, hold day t+1
D["er5"] = (D.c5 / D.o1 - 1) - (D.spy_c5 / D.spy_o1 - 1)    # excess return, hold t+1 .. t+5
ok = {h: (D[f"er{h}"].notna() & ~D.bad & ~D.thin_fwd).values for h in (1, 5)}

long_syms = [s for s in first_date.index if first_date[s] <= pd.Timestamp("2019-02-01") and s not in ETFS]
uni_long = D.symbol.isin(long_syms).values
print(f"rows: {len(D):,} | symbols: {D.symbol.nunique()} | full-history symbols: {len(long_syms)}")

# ------------------------------------------------------------------ tags
T = {}
def add(name, mask): T[name] = np.asarray(mask, dtype=bool)
z = D.gap_z
add("gap=up_big", z > 2); add("gap=up", (z > .5) & (z <= 2)); add("gap=down", (z < -.5) & (z >= -2)); add("gap=down_big", z < -2)
z = D.ret_z
add("day=up_big", z > 2); add("day=up", (z > .5) & (z <= 2)); add("day=down", (z < -.5) & (z >= -2)); add("day=down_big", z < -2)
add("vol=spike", D.vol_ratio > 2.5); add("vol=high", (D.vol_ratio > 1.4) & (D.vol_ratio <= 2.5)); add("vol=low", D.vol_ratio < .7)
add("range=wide", D.rng_ratio > 1.8); add("range=narrow", D.rng_ratio < .6)
add("new20_high", D.hi20); add("new20_low", D.lo20)
add("trend5=up", D.tr5_z > 1); add("trend5=down", D.tr5_z < -1)
add("trend20=up", D.tr20_z > 1.5); add("trend20=down", D.tr20_z < -1.5)
add("ma50=above", D.ma50_gap > 0); add("ma50=below", D.ma50_gap < 0)
add("close=top", D.cloc > .8); add("close=bottom", D.cloc < .2)
add("event=up", D.ev_up); add("event=down", D.ev_dn); add("post_event=up", D.post_up); add("post_event=down", D.post_dn)
z = D.spy_ret_z
add("spy=up", z > .7); add("spy=down", z < -.7); add("spy=crash", z < -2)
add("spy200=bull", D.spy_ma200_gap > 0); add("spy200=bear", D.spy_ma200_gap < 0)
rel = (D.ret - D.spy_ret) / D.sig
add("rel=strong", rel > 1.5); add("rel=weak", rel < -1.5)
for i, nm in enumerate(["mon", "tue", "wed", "thu", "fri"]):
    add(f"dow={nm}", D.date.dt.dayofweek == i)
F = pd.DataFrame(T)
Fnp, cols = F.values, list(F.columns)
cidx = {c: i for i, c in enumerate(cols)}
print("tags:", len(cols), "| build time:", round(time.time() - T0), "s")

# ------------------------------------------------------------------ rule mining (own rule extraction; no association_rules)
def mine(tr, up):
    X = F.iloc[tr].copy()
    X["out=up"], X["out=down"] = up, ~up
    freq = apriori(X, min_support=max(MIN_COUNT / len(X), 0.01), use_colnames=True, max_len=MAX_LEN)
    sup = {frozenset(map(str, s)): v for s, v in zip(freq.itemsets, freq.support)}
    rules = []
    for s, v in sup.items():
        outs = [x for x in s if x.startswith("out=")]
        if len(outs) != 1 or len(s) < 2: continue
        a = s - {outs[0]}
        conf = v / sup[a]
        lift = conf / sup[frozenset([outs[0]])]
        if conf >= MIN_CONF and lift >= MIN_LIFT:
            rules.append((sorted(a), outs[0], conf, int(round(v * len(X)))))
    return rules

def apply_rules(rules, te):
    Fte = Fnp[te]
    side, conf = np.zeros(len(te), dtype=int), np.zeros(len(te))
    for a, out, cf, n in sorted(rules, key=lambda r: r[2]):     # higher confidence overwrites lower
        m = Fte[:, [cidx[x] for x in a]].all(axis=1)
        side[m] = 1 if out.endswith("up") else -1
        conf[m] = cf
    return side, conf

# ------------------------------------------------------------------ null control: shuffle returns among stocks within each day
groups = list(D.groupby("date").indices.values())
idx_groups = {h: [g[ok[h][g]] for g in groups] for h in (1, 5)}
def permute(er, h, rng):
    out = er.copy()
    for g in idx_groups[h]:
        if len(g) > 1: out[g] = er[rng.permutation(g)]
    return out

# ------------------------------------------------------------------ walk-forward by year
def walk(h, er):
    rows = []
    for Y in YEARS:
        cut = np.datetime64(f"{Y}-01-01") - np.timedelta64(10, "D")     # 10-day gap, no leakage
        tr = np.where(ok[h] & uni_long & (D.date.values < cut))[0]
        te = np.where(ok[h] & uni_long & (D.year.values == Y))[0]
        if len(tr) < 5000 or len(te) == 0: continue
        side, conf = apply_rules(mine(tr, er[tr] > 0), te)
        s = side != 0
        if s.sum() == 0: continue
        gross = 1e4 * side[s] * er[te][s]
        rows.append(pd.DataFrame({"year": Y, "side": side[s], "gross": gross, "net": gross - COST_BPS}))
    return pd.concat(rows) if rows else pd.DataFrame(columns=["year", "side", "gross", "net"])

def holdout(h, er):
    tr = np.where(ok[h] & uni_long & (D.date.values < np.datetime64("2023-12-20")))[0]
    rules = mine(tr, er[tr] > 0)
    res = {}
    for name, m in [("NEW stocks 2024+ (never seen)", ~uni_long), ("same stocks 2024+ (rules frozen)", uni_long)]:
        te = np.where(ok[h] & m & (D.year.values >= 2024))[0]
        side, _ = apply_rules(rules, te)
        s = side != 0
        res[name] = 1e4 * side[s] * er[te][s] - COST_BPS
    return res, len(rules)

def pr(label, x):
    if len(x) == 0: print(f"  {label}: no trades"); return np.nan
    print(f"  {label}: trades={len(x):,} | win%={100*(x>0).mean():.1f} | avg net={x.mean():.1f} bps | median={np.median(x):.1f}")
    return x.mean()

for h in (1, 5):
    print(f"\n################ HORIZON {h}d (enter next open, hold {h} day{'s' if h > 1 else ''}) ################")
    er = D[f"er{h}"].clip(-0.4, 0.4).values
    t1 = time.time()

    print("\n--- WALK-FORWARD (rules mined on earlier years only), 49 full-history stocks ---")
    real = walk(h, er)
    if len(real):
        tab = real.groupby("year").agg(trades=("net", "size"), win=("net", lambda x: 100 * (x > 0).mean()),
                                       gross_bps=("gross", "mean"), net_bps=("net", "mean")).round(1)
        print(tab.to_string())
        real_avg = pr("POOLED", real.net.values)
        print(f"  long-side avg net: {real[real.side == 1].net.mean():.1f} | short-side avg net: {real[real.side == -1].net.mean():.1f}")
    else:
        real_avg = np.nan; print("  no trades")
    if N_SHUFFLES:
        sh = []
        for sd in range(N_SHUFFLES):
            r = walk(h, permute(er, h, np.random.default_rng(sd)))
            sh.append(r.net.mean() if len(r) else np.nan)
        sh = np.array(sh, dtype=float)
        print(f"  SHUFFLED controls: avg net {np.nanmean(sh):.1f} bps (std {np.nanstd(sh):.1f}) | "
              f"fraction of shuffles >= real: {np.nanmean(sh >= real_avg):.2f}")

    print("\n--- HOLDOUT (rules mined on full-history stocks through 2023, then frozen) ---")
    res, nr = holdout(h, er)
    print(f"  rules mined: {nr}")
    real_h = {k: pr(k, v) for k, v in res.items()}
    if N_SHUFFLES:
        shh = {k: [] for k in res}
        for sd in range(N_SHUFFLES):
            r, _ = holdout(h, permute(er, h, np.random.default_rng(100 + sd)))
            for k, v in r.items(): shh[k].append(v.mean() if len(v) else np.nan)
        for k in res:
            a = np.array(shh[k], dtype=float)
            print(f"  SHUFFLED {k}: avg net {np.nanmean(a):.1f} (std {np.nanstd(a):.1f}) | fraction >= real: {np.nanmean(a >= real_h[k]):.2f}")
    print(f"  ({time.time() - t1:.0f}s for this horizon)")

# ------------------------------------------------------------------ in-sample rules for reference
rows = []
for h in (1, 5):
    er = D[f"er{h}"].clip(-0.4, 0.4).values
    tr = np.where(ok[h] & uni_long)[0]
    for a, out, cf, n in mine(tr, er[tr] > 0):
        rows.append({"horizon": f"{h}d", "if": " & ".join(a), "then": out, "conf": round(cf, 3), "n": n})
fin = pd.DataFrame(rows).sort_values("conf", ascending=False) if rows else pd.DataFrame()
fin.to_csv("final_rules_price.csv", index=False)
print("\nrules mined on ALL full-history data (in-sample, reference only) -> final_rules_price.csv")
print(fin.head(15).to_string(index=False) if len(fin) else "none")
print(f"\ntotal runtime: {time.time() - T0:.0f}s")