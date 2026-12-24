#!/usr/bin/env python3
"""
Extended 15m data download — 365 days (1 year) for long-term strategy validation.

Saves directly to data/cache_extended/ to avoid overwriting existing 90-day cache.

Usage:
    uv run python scripts/download_extended_data.py
"""

import os
import sys
import json
import gzip
import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from tqdm import tqdm

# ── Configuration ──
INTERVAL = "15m"
DAYS = 365  # 1 year
BARS_PER_DAY = 96  # 15m = 96 bars/day

# Same 30 coins as production
TOP_COINS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT",
    "DOGEUSDT", "ADAUSDT", "TRXUSDT", "AVAXUSDT", "LINKUSDT",
    "SUIUSDT", "TONUSDT", "XLMUSDT", "DOTUSDT", "HBARUSDT",
    "LTCUSDT", "1000SHIBUSDT", "BCHUSDT", "UNIUSDT", "NEARUSDT",
    "APTUSDT", "1000PEPEUSDT", "ICPUSDT", "AAVEUSDT", "FETUSDT",
    "FILUSDT", "ARBUSDT", "ATOMUSDT", "OPUSDT", "INJUSDT"
]

OUTPUT_DIR = Path("data/cache_extended")


def download_symbol_chunked(client, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Download closed USDT-M futures klines. Empty if any batch keeps failing."""
    from quantbox.core.config import Config
    from quantbox.data.downloader import DataDownloader

    df = DataDownloader(client, Config()).download_klines(symbol, INTERVAL, start, end, use_cache=False)
    if df is None:
        return pd.DataFrame()
    # Column names used by the existing cache files
    return df.rename(columns={
        'Taker Buy Base Asset Volume': 'Taker Buy Base',
        'Taker Buy Quote Asset Volume': 'Taker Buy Quote',
    })


def main():
    from quantbox.core.settings import get_settings
    from binance.client import Client
    
    settings = get_settings()
    
    print("🔌 Connecting to Binance...")
    client = Client(settings.binance_api_key, settings.binance_api_secret)
    
    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=DAYS)
    
    print(f"\n📊 Extended Data Download")
    print(f"   Period: {start_date.strftime('%Y-%m-%d')} → {end_date.strftime('%Y-%m-%d')}")
    print(f"   Days: {DAYS}")
    print(f"   Expected bars/coin: ~{DAYS * BARS_PER_DAY:,}")
    print(f"   Coins: {len(TOP_COINS)}")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    all_data = {}
    failed = []
    
    for i, symbol in enumerate(TOP_COINS):
        cache_file = OUTPUT_DIR / f"{symbol}_15m_{DAYS}d.pkl.gz"
        
        # Skip if already downloaded
        if cache_file.exists():
            print(f"  [{i+1}/{len(TOP_COINS)}] {symbol}: cached, loading...")
            with gzip.open(cache_file, 'rb') as f:
                df = pickle.load(f)
            all_data[symbol] = df
            print(f"    ✓ {len(df)} bars, {df.index.min()} → {df.index.max()}")
            continue
        
        print(f"  [{i+1}/{len(TOP_COINS)}] {symbol}: downloading...")
        try:
            df = download_symbol_chunked(client, symbol, start_date, end_date)
            if len(df) > 0:
                all_data[symbol] = df
                # Save to disk
                with gzip.open(cache_file, 'wb') as f:
                    pickle.dump(df, f)
                print(f"    ✓ {len(df)} bars, {df.index.min()} → {df.index.max()}")
            else:
                failed.append(symbol)
                print(f"    ✗ No data")
        except Exception as e:
            failed.append(symbol)
            print(f"    ✗ Error: {e}")
    
    # Summary
    print(f"\n{'='*60}")
    print(f"✅ Download Complete!")
    print(f"   Success: {len(all_data)}/{len(TOP_COINS)} coins")
    if failed:
        print(f"   Failed: {', '.join(failed)}")
    
    total_bars = sum(len(df) for df in all_data.values())
    print(f"   Total bars: {total_bars:,}")
    
    # Date range alignment check
    if all_data:
        starts = [df.index.min() for df in all_data.values()]
        ends = [df.index.max() for df in all_data.values()]
        print(f"   Common range: {max(starts)} → {min(ends)}")
        common_bars = len(list(all_data.values())[0].loc[max(starts):min(ends)])
        print(f"   Common bars: ~{common_bars:,}")
    
    cache_size = sum(f.stat().st_size for f in OUTPUT_DIR.glob("*.pkl.gz"))
    print(f"   Cache size: {cache_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
