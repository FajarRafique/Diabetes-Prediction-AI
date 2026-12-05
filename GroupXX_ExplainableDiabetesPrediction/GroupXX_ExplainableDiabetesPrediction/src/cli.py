"""cli.py - the --split option shared by the numbered scripts, and where alternative runs write to."""
import argparse
from pathlib import Path

from .config import RESULTS, SPLIT_MODE


def parse_args(description: str):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--split", choices=["group", "stratified"], default=SPLIT_MODE,
                   help=f"train/test split: 'group' (report: group-aware, default) or 'stratified' (plain row split). "
                        f"Default: {SPLIT_MODE}")
    return p.parse_args()


def out_dir(base: Path, mode: str) -> Path:
    """Results for the default split go to Results/<folder>; other splits to Results/alt_split_<mode>/<folder>."""
    if mode == SPLIT_MODE:
        return base
    return RESULTS / f"alt_split_{mode}" / base.name
