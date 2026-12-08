import sqlite3
DB = "D:/MarketDatabase_20261204T165702867493Z/intraday_5m.sqlite"
    
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
def show(v):
    s = str(v); return s[:150] + "..." if len(s) > 150 else s

for t in ["news_raw", "news_gate", "news_enriched", "news_queue", "labels_forward_returns", "bars_5m"]:
    print("\n=====", t, "=====")
    for r in con.execute(f"PRAGMA table_info({t})"):
        print("  col:", r[1], r[2])
    cur = con.execute(f"SELECT * FROM {t} LIMIT 2")
    names = [d[0] for d in cur.description]
    for row in cur.fetchall():
        print("  row:", {n: show(v) for n, v in zip(names, row)})