import sqlite3
import pandas as pd

DB = "D:/MarketDatabase_20261204T165702867493Z/intraday_5m.sqlite"
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
enr = pd.read_sql("SELECT news_id, enriched_at_utc, enrich_error FROM news_enriched", con)
lab = pd.read_sql("SELECT news_id, symbol, published_at_utc, ret_1d FROM labels_forward_returns", con)
raw = pd.read_sql("SELECT news_id, symbol, published_at_utc FROM news_raw", con)
q   = pd.read_sql("SELECT news_id, status FROM news_queue", con)
con.close()

enr["symbol"] = enr.news_id.str.split(":").str[0]
enr["date"] = enr.news_id.str.split(":").str[1].str[:10]
lab["date"] = lab.published_at_utc.str[:10]
raw["date"] = raw.published_at_utc.str[:10]

print("ENRICHED dates:", enr.date.min(), "->", enr.date.max(), "| symbols:", enr.symbol.nunique())
print("LABELS   dates:", lab.date.min(), "->", lab.date.max(), "| symbols:", lab.symbol.nunique())
print("RAW      dates:", raw.date.min(), "->", raw.date.max(), "| symbols:", raw.symbol.nunique())
print("\nsymbols in both enriched & labels:", len(set(enr.symbol) & set(lab.symbol)))
print("dates in both enriched & labels:", len(set(enr.date) & set(lab.date)))
print("enrich_error values:\n", enr.enrich_error.astype(str).value_counts().head(5).to_string())
print("\nenriched IDs also in news_raw:", enr.news_id.isin(raw.news_id).sum())
print("enriched IDs also in news_queue:", enr.news_id.isin(q.news_id).sum())
print("\nenriched dates by count:\n", enr.date.value_counts().sort_index().head(15).to_string())
print("\nlabel ret_1d null count:", lab.ret_1d.isna().sum(), "of", len(lab))
print("\nsample enriched IDs:", enr.news_id.head(5).tolist())
print("sample label IDs:", lab.news_id.head(3).tolist())