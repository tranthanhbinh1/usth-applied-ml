"""Read the splits written by the prepare stage."""

from pathlib import Path

import pandas as pd


def load_split(processed_dir: str, *names: str) -> pd.DataFrame:
    parts = [
        pd.read_csv(Path(processed_dir) / f"{name}.csv", keep_default_na=False) for name in names
    ]
    return pd.concat(parts, ignore_index=True)
