#!/usr/bin/env python3
"""Read-only explorer for one recommendation run."""

from __future__ import annotations

from pool_bo.scripts.virtual_library_viewer import main


if __name__ == "__main__":
    main(mode="recommendation")
