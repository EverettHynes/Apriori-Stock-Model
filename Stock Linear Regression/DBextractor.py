
import sqlite3
import os

# Original database on the server (read-only)
SERVER_DB_URI = (
    "file:////192.168.1.95/CS-CLASSROOM/"
    "intraday_5m.sqlite?mode=ro&immutable=1"
)

# New database saved on your computer
OUTPUT_DB = "stock_model_data.db"

# Stocks to extract
STOCKS = ("PSX", "AAPL", "COP", "SLB", "HAL")

START_DATE = "2025-01-01"
END_DATE = "2026-01-01"


# Connect to the original server database
server_conn = sqlite3.connect(SERVER_DB_URI, uri=True)

# Create the smaller local database
if os.path.exists(OUTPUT_DB):
    os.remove(OUTPUT_DB)

local_conn = sqlite3.connect(OUTPUT_DB)


# SQL query to select and calculate the model data
query = """
WITH base AS (
    SELECT
        symbol,
        ts_utc,
        DATE(ts_utc) AS trading_date,
        high,
        low,
        close,
        volume
    FROM bars_5m
    WHERE symbol IN (?, ?, ?, ?, ?)
      AND ts_utc >= ?
      AND ts_utc < ?
),

windowed AS (
    SELECT
        *,

        LAG(close, 6) OVER (
            PARTITION BY symbol, trading_date
            ORDER BY ts_utc
        ) AS previous_close,

        LAG(ts_utc, 6) OVER (
            PARTITION BY symbol, trading_date
            ORDER BY ts_utc
        ) AS previous_time,

        LEAD(close, 6) OVER (
            PARTITION BY symbol, trading_date
            ORDER BY ts_utc
        ) AS future_close,

        LEAD(ts_utc, 6) OVER (
            PARTITION BY symbol, trading_date
            ORDER BY ts_utc
        ) AS future_time

    FROM base
)

SELECT
    symbol,
    ts_utc,
    future_time,
    close AS current_close,
    volume,

    (close - previous_close)
        / previous_close * 100 AS recent_return_pct,

    (high - low)
        / close * 100 AS range_pct,

    (future_close - close)
        / close * 100 AS future_return_pct

FROM windowed

WHERE previous_close IS NOT NULL
  AND future_close IS NOT NULL
  AND previous_close != 0
  AND close != 0

  -- Previous observation must be exactly 30 minutes earlier
  AND strftime('%s', ts_utc)
      - strftime('%s', previous_time) = 1800

  -- Future observation must be exactly 30 minutes later
  AND strftime('%s', future_time)
      - strftime('%s', ts_utc) = 1800;
"""


# Create the table in the new local database
local_conn.execute("""
CREATE TABLE model_data (
    symbol TEXT,
    ts_utc TEXT,
    future_time TEXT,
    current_close REAL,
    volume REAL,
    recent_return_pct REAL,
    range_pct REAL,
    future_return_pct REAL
)
""")


# IMPORTANT: Run the query on the SERVER database
cursor = server_conn.execute(
    query,
    (*STOCKS, START_DATE, END_DATE)
)


# Copy results into the LOCAL database in batches
total_records = 0

while True:
    rows = cursor.fetchmany(5000)

    if not rows:
        break

    local_conn.executemany("""
        INSERT INTO model_data
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)

    local_conn.commit()

    total_records += len(rows)

    print(f"Copied {total_records:,} records...")


# Create an index to make future searches faster
local_conn.execute("""
CREATE INDEX idx_model_symbol_time
ON model_data(symbol, ts_utc)
""")

local_conn.commit()


# Display final results
count = local_conn.execute(
    "SELECT COUNT(*) FROM model_data"
).fetchone()[0]

print("\nExtraction complete!")
print(f"Total records: {count:,}")
print(f"Saved database: {OUTPUT_DB}")


# Close both connections
server_conn.close()
local_conn.close()
