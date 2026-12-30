"""Create test-only batch fixtures under tests/fixtures/ strictly separated from training data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FIX_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
FIX_DIR.mkdir(parents=True, exist_ok=True)


def build_fixtures() -> None:
    src_20 = FIX_DIR / "ibm_telco_batch_20.csv"
    if not src_20.exists():
        raise FileNotFoundError(f"Expected supplied fixture at {src_20}")
    df20 = pd.read_csv(src_20)

    # 1. Excel variant of the supplied 20-row batch
    df20.to_excel(FIX_DIR / "ibm_telco_batch_20.xlsx", index=False)

    # 2. 5,001-row stress-test CSV (verifies 10 chunks of 500 + final 1-row chunk!)
    # Explicitly labeled synthetic test fixture derived by repeating & perturbing supplied test file rows.
    rng = np.random.default_rng(42)
    repeats = int(np.ceil(5001 / len(df20)))
    big = pd.concat([df20] * repeats, ignore_index=True).iloc[:5001].copy()
    big["customerID"] = [f"SYNTH-TEST-{i + 1:05d}" for i in range(5001)]
    big["tenure"] = np.clip(big["tenure"].astype(int) + rng.integers(-5, 6, size=5001), 0, 72)
    big["MonthlyCharges"] = np.round(np.clip(big["MonthlyCharges"].astype(float) + rng.normal(0, 4.0, size=5001), 18.0, 120.0), 2)
    big["TotalCharges"] = np.round(big["tenure"] * big["MonthlyCharges"], 2)
    big.to_csv(FIX_DIR / "ibm_telco_batch_5001.csv", index=False)

    # 3. Invalid batch CSV (blank row, bad numeric text, missing required fields)
    bad = df20.iloc[:5].copy()
    bad = bad.astype(object)
    bad.loc[1, "MonthlyCharges"] = "NOT_A_NUMBER"
    bad.loc[2, "tenure"] = -999
    bad.loc[3, :] = None
    bad.to_csv(FIX_DIR / "ibm_telco_batch_invalid.csv", index=False)

    print(f"Fixtures ready in {FIX_DIR}:")
    for p in sorted(FIX_DIR.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_fixtures()
