import sqlite3, re
import numpy as np
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

DB = "D:/MarketDatabase_20261204T165702867493Z/intraday_5m.sqlite"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
enr = pd.read_sql("SELECT * FROM news_enriched", con)
lab = pd.read_sql("SELECT * FROM labels_forward_returns", con)
con.close()

# ---- clean + join ----
enr = enr[enr["enrich_error"].isna() | enr["enrich_error"].isin(["None", ""])].copy()
enr["symbol"] = enr["news_id"].str.split(":").str[0]
enr["date"] = enr["news_id"].str.split(":").str[1].str[:10]
lab["date"] = lab["published_at_utc"].str[:10]
print("enriched rows:", len(enr), "| label rows:", len(lab))
print("exact news_id matches:", enr["news_id"].isin(lab["news_id"]).sum())

lab1 = lab.sort_values("published_at_utc").drop_duplicates(["symbol", "date"])
df = enr.merge(lab1, on=["symbol", "date"], how="inner", suffixes=("", "_lab"))
df = df.dropna(subset=["excess_ret_1d", "excess_ret_5d"])
df = df.sort_values("published_at_utc").reset_index(drop=True)
print("matched on symbol+date (with 1d/5d labels):", len(df))
if len(df) < 30:
    raise SystemExit("Too few matched rows to mine. Paste the output above and we'll fix the join.")

# ---- turn each news item into a basket of tags ----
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
    for h in ["1d", "5d"]:   # outcome tags (excess return vs market)
        t.append(f"out_{h}=up" if r[f"label_excess_up_{h}"] == 1 else f"out_{h}=down")
    return set(t)

df["basket"] = df.apply(basket, axis=1)
for col in ["sentiment", "surprise_direction", "time_sensitivity"]:
    print(f"\n{col} values:\n", df[col].astype(str).str.lower().value_counts().head(6).to_string())

# ---- time-based split: oldest 70% train, newest 30% test ----
cut = int(len(df) * 0.7)
train, test = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
print(f"\ntrain: {len(train)} rows | test: {len(test)} rows")

te = TransactionEncoder()
X = pd.DataFrame(te.fit(list(train["basket"])).transform(list(train["basket"])), columns=te.columns_)
freq = apriori(X, min_support=max(0.03, 8 / len(train)), use_colnames=True, max_len=3)
rules = association_rules(freq, metric="lift", min_threshold=1.1)
rules = rules[
    rules.consequents.apply(lambda s: len(s) == 1 and next(iter(s)).startswith("out_"))
    & rules.antecedents.apply(lambda s: not any(x.startswith("out_") for x in s))
    & (rules.confidence >= 0.6)
]
print("candidate rules from train:", len(rules))

# ---- test each rule on the unseen newest 30% ----
test_sets = list(test["basket"])
rows = []
for _, ru in rules.iterrows():
    a, c = set(ru.antecedents), next(iter(ru.consequents))
    h, side = re.match(r"out_(\w+)=(up|down)", c).groups()
    m = np.array([a <= b for b in test_sets])
    n = int(m.sum())
    if n == 0:
        continue
    hit = np.mean([c in test_sets[i] for i in np.where(m)[0]])
    base = np.mean([c in b for b in test_sets])
    sign = 1 if side == "up" else -1
    rows.append({
        "if": " & ".join(sorted(a)), "then": c,
        "train_conf": round(ru.confidence, 2), "train_lift": round(ru.lift, 2),
        "test_n": n, "test_hit": round(hit, 2), "test_base": round(base, 2),
        "test_avg_ret_%": round(100 * (sign * test.loc[m, f"excess_ret_{h}"]).mean(), 2),
    })

out = pd.DataFrame(rows).sort_values("train_lift", ascending=False) if rows else pd.DataFrame()
print("\n=== rules tested on unseen data ===")
print(out.head(25).to_string(index=False) if len(out) else "no rules matched the test set")
out.to_csv("rules_eval.csv", index=False)