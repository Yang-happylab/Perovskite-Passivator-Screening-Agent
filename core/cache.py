# -*- coding: utf-8 -*-
"""
Unified JSON cache helpers.

Source caches never expire by age. Existing files are read as-is; callers may
replace them only through their explicit manual refresh command.

Usage::

    from pool_bo.core.cache import load_json_cache, save_json_cache

    df, info = load_json_cache(path)  # manual-refresh cache
    if df is None:
        df = ...  # rebuild
        save_json_cache(path, df)
"""

import datetime as _dt
import json
import logging
import os
from typing import Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


def load_json_cache(cache_path: str) -> Tuple[Optional[pd.DataFrame], str]:
    """Load a manual-refresh JSON cache as a DataFrame.

    Args:
        cache_path: path to the JSON file (list-of-records format).
    Returns:
        (df, info) - df is None when the cache is missing or invalid;
                      info is a short human-readable status string suitable
                      for logging.
    """
    if not os.path.exists(cache_path):
        return None, "no cache file"

    try:
        mtime = _dt.datetime.fromtimestamp(os.path.getmtime(cache_path))
        age = (_dt.datetime.now() - mtime).days
        info = f"cached {mtime.strftime('%Y-%m-%d %H:%M')} ({age}d ago)"
        info += " - manual refresh only"
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data) if data else pd.DataFrame()
        return df, info
    except Exception as e:
        return None, f"cache read error: {e}"


def save_json_cache(cache_path: str, df: pd.DataFrame) -> bool:
    """Persist a DataFrame to JSON (list-of-records).  Returns success.

    Creates parent directories as needed. Failures are logged and returned as
    ``False`` so the calling refresh command can fail visibly.
    """
    try:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        # Replace NaN with None so it serialises to standard JSON `null`.
        # Without this, json.dump emits a non-standard `NaN` literal (pandas
        # to_dict keeps float('nan') for missing cells), which corrupts the
        # cache: on reload pandas reads those cells as NaN and downstream
        # source tagging collapses to "unknown".
        records = df.where(pd.notna(df), None).to_dict(orient="records")
        tmp_path = cache_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)
        os.replace(tmp_path, cache_path)
        return True
    except Exception as e:
        logger.warning("Failed to write cache %s: %s", cache_path, e)
        return False
