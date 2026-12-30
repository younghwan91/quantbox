#!/usr/bin/env python3
"""
Multi-timeframe data download — 5m, 1h, 4h for MTF trading research.

Downloads 365 days of data for each timeframe to complement
the existing 15m data in data/cache_extended/.

Usage:
    uv run python scripts/download_mtf_data.py
    uv run python scripts/download_mtf_data.py --interval 5m
    uv run python scripts/download_mtf_data.py --interval 4h
"""

import os
import sys
import gzip
import pickle
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import pandas as pd

# ── Configuration ──
DAYS = 365

BARS_PER_DAY = {
    "5m": 288,
    "15m": 96,
    "1h": 24,
    "4h": 6,
}

TOP_COINS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT",
    "DOGEUSDT", "ADAUSDT", "TRXUSDT", "AVAXUSDT", "LINKUSDT",
    "SUIUSDT", "TONUSDT", "XLMUSDT", "DOTUSDT", "HBARUSDT",
    "LTCUSDT", "1000SHIBUSDT", "BCHUSDT", "UNIUSDT", "NEARUSDT",
    "APTUSDT", "1000PEPEUSDT", "ICPUSDT", "AAVEUSDT", "FETUSDT",
    "FILUSDT", "ARBUSDT", "ATOMUSDT", "OPUSDT", "INJUSDT"
]

OUTPUT_DIR = Path("data/cache_extended")


def download_symbol_chunked(client, symbol: str, interval: str,
                             start: datetime, end: datetime) -> pd.DataFrame:
    """Download closed USDT-M futures klines. Empty if any batch keeps failing."""
    from quantbox.core.config import Config
    from quantbox.data.downloader import DataDownloader

    df = DataDownloader(client, Config()).download_klines(symbol, interval, start, end, use_cache=False)
    if df is None:
        return pd.DataFrame()
    # Column names used by the existing cache files
    return df.rename(columns={
        'Taker Buy Base Asset Volume': 'Taker Buy Base',
        'Taker Buy Quote Asset Volume': 'Taker Buy Quote',
    })


def main():
    parser = argparse.ArgumentParser(description="Download multi-TF data")
    parser.add_argument("--interval", default="all",
                        choices=["5m", "1h", "4h", "all"],
                        help="Timeframe to download (default: all)")
    args = parser.parse_args()

    from quantbox.core.settings import get_settings
    from binance.client import Client

    settings = get_settings()

    print("🔌 Connecting to Binance...")
    client = Client(settings.binance_api_key, settings.binance_api_secret)

    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=DAYS)

    intervals = ["5m", "1h", "4h"] if args.interval == "all" else [args.interval]

    for interval in intervals:
        bpd = BARS_PER_DAY[interval]
        print(f"\n{'='*60}")
        print(f"📊 Downloading {interval} data")
        print(f"   Period: {start_date.strftime('%Y-%m-%d')} → {end_date.strftime('%Y-%m-%d')}")
        print(f"   Expected bars/coin: ~{DAYS * bpd:,}")
        print(f"   Coins: {len(TOP_COINS)}")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        success = 0
        failed = []

        for i, symbol in enumerate(TOP_COINS):
            cache_file = OUTPUT_DIR / f"{symbol}_{interval}_{DAYS}d.pkl.gz"

            if cache_file.exists():
                print(f"  [{i+1}/{len(TOP_COINS)}] {symbol} ({interval}): cached ✓")
                success += 1
                continue

            print(f"  [{i+1}/{len(TOP_COINS)}] {symbol} ({interval}): downloading...")
            try:
                df = download_symbol_chunked(client, symbol, interval, start_date, end_date)
                if len(df) > 0:
                    with gzip.open(cache_file, 'wb') as f:
                        pickle.dump(df, f)
                    print(f"    ✓ {len(df)} bars")
                    success += 1
                else:
                    failed.append(symbol)
                    print(f"    ✗ No data")
            except Exception as e:
                failed.append(symbol)
                print(f"    ✗ Error: {e}")

        print(f"\n  {interval}: {success}/{len(TOP_COINS)} coins downloaded")
        if failed:
            print(f"  Failed: {', '.join(failed)}")

    cache_size = sum(f.stat().st_size for f in OUTPUT_DIR.glob("*.pkl.gz"))
    print(f"\n📦 Total cache size: {cache_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
