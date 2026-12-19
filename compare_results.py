"""Compare all numerical CSVs and report timing differences separately."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    reference = Path(__file__).resolve().parent / "reference"
    for source in sorted(reference.glob("*.csv")):
        a = pd.read_csv(source)
        b = pd.read_csv(args.results / source.name)
        if a.shape != b.shape or not a.columns.equals(b.columns):
            raise ValueError(source.name)
        delta = 0.
        for key in a.columns:
            x, y = a[key], b[key]
            if x.dtype.kind == "f":
                if not x.isna().equals(y.isna()):
                    raise ValueError(f"Missing values differ in {source.name}, {key}")
                diff = float((x-y).abs().max())
                if key in ("time_median_us", "time_iqr_us"):
                    print(f"  {key} maximum absolute difference {diff:.6g}")
                    continue
                delta = max(delta, diff)
                np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-8,equal_nan=True,err_msg=key)
            else:
                pd.testing.assert_series_equal(x,y,check_names=True)
        print(f"{source.name}  {len(a)} rows  max absolute difference {delta:.4g}")

if __name__ == "__main__":
    main()

