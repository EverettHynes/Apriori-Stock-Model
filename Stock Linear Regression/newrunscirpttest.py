import os, sqlite3, time
import numpy as np
import pandas as pd

DB = "D:/MarketDatabase_20261204T165702867493Z/intraday_5m.sqlite"
OUT = "daily_bars.csv"
N_SYMBOLS = 150            # raise later to build more; reruns only add the missing ones
START = "2019-01-01"       # earliest date to load (keeps 2020, 2022 and 2025-26 in the test)

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
t0 = time.time()

# ---- if a previous run was stopped, drop the last symbol (it may be half-written) and rebuild it
done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    if len(prev):
        last = prev.symbol.iloc[-1]
        prev = prev[prev.symbol != last]
        prev.to_csv(OUT, index=False)
        done = set(prev.symbol.unique())
        print(f"resuming: {len(done)} symbols already built (re-doing '{last}')")

# ---- pick the most liquid symbols (ranked by number of 5-minute bars; much faster than 1-minute)
print("ranking symbols by bar count (can take a few minutes) ...")
cnt = pd.read_sql("SELECT symbol, COUNT(*) AS n FROM bars_5m GROUP BY symbol", con)
print(f"done in {time.time()-t0:.0f}s | symbols in table: {len(cnt)}")
cnt = cnt[cnt.symbol.str.fullmatch(r"[A-Z]{1,5}")]
syms = cnt.sort_values("n", ascending=False).head(N_SYMBOLS).symbol.tolist()
for must in ("SPY", "QQQ"):
    if must not in syms and must in set(cnt.symbol):
        syms.append(must)
print("symbols to build:", len(syms))

# ---- build daily bars from 1-minute bars, one symbol at a time
for k, s in enumerate(syms):
    if s in done:
        continue
    t = time.time()
    b = pd.read_sql(
        "SELECT ts_utc, open, high, low, close, volume, source_pri FROM bars_1m "
        "WHERE symbol=? AND ts_utc>=?", con, params=[s, START])
    if b.empty:
        continue
    b["ts"] = pd.to_datetime(b.ts_utc, utc=True)
    b = b.sort_values(["ts", "source_pri"]).drop_duplicates("ts")
    et = b.ts.dt.tz_convert("America/New_York")
    tod = et.dt.hour * 60 + et.dt.minute
    keep = (tod >= 570) & (tod < 960)                        # regular hours 9:30-16:00 ET
    b, et = b[keep].copy(), et[keep]
    b["date"] = et.dt.date
    g = b.groupby("date")
    d = pd.DataFrame({
        "open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
        "close": g.close.last(), "volume": g.volume.sum(), "nbars": g.size(),
    }).reset_index()
    d.insert(0, "symbol", s)
    d.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"[{k+1}/{len(syms)}] {s}: {len(d)} days, {len(b):,} bars, {time.time()-t:.0f}s")
con.close()

# ---------------- coverage summary: paste everything below back to me ----------------
d = pd.read_csv(OUT, parse_dates=["date"])
d = d.sort_values(["symbol", "date"])
d["ret"] = d.groupby("symbol").close.pct_change()
d["year"] = d.date.dt.year
print("\n=== COVERAGE ===")
print("symbols:", d.symbol.nunique(), "| symbol-days:", len(d), "|", d.date.min().date(), "->", d.date.max().date())
y = d.groupby("year").agg(symbols=("symbol", "nunique"), symbol_days=("symbol", "size"),
                          median_bars_per_day=("nbars", "median"))
print(y.to_string())
per = d.groupby("symbol").size()
print("\ndays per symbol (min / median / max):", per.min(), per.median(), per.max())
print("days with < 100 minute bars:", round(100 * (d.nbars < 100).mean(), 1), "%")
print("day-to-day moves over 35% (likely splits or bad bars):", int((d.ret.abs() > 0.35).sum()))
spy = d[d.symbol == "SPY"]
if len(spy):
    print("SPY days:", len(spy), "| SPY total return (raw):", round(spy.close.iloc[-1] / spy.close.iloc[0] - 1, 2))
print(f"\ntotal runtime: {time.time()-t0:.0f}s")