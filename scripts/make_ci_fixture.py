"""Write the tiny SYNTHETIC fixture used by CI and unit tests.

It has the same columns as the IEEE-CIS files but contains no real data and is never used for
reported results. Same seed, same bytes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tests" / "fixtures" / "ci_raw"
N_ROWS = 1600
N_CARDS = 60
SPAN_SECONDS = 182 * 86400  # same length as the real data


def build_fixture(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dt = np.sort(rng.integers(86400, 86400 + SPAN_SECONDS, N_ROWS))
    # Force same-second peers so the "no same-second leakage" rule is really exercised.
    dt[1::25] = dt[0::25][: len(dt[1::25])]
    card = rng.integers(0, N_CARDS, N_ROWS)
    card[1::25] = card[0::25][: len(card[1::25])]
    amount = np.round(rng.lognormal(4.0, 1.0, N_ROWS), 3)
    signal = rng.normal(size=N_ROWS)
    fraud_logit = -3.4 + 1.6 * signal + 0.4 * (np.log(amount) - 4.0)
    is_fraud = (rng.random(N_ROWS) < 1 / (1 + np.exp(-fraud_logit))).astype(int)

    cols: dict[str, object] = {
        "TransactionID": np.arange(1, N_ROWS + 1),
        "isFraud": is_fraud,
        "TransactionDT": dt,
        "TransactionAmt": amount,
        "ProductCD": rng.choice(list("CHRSW"), N_ROWS, p=[0.12, 0.06, 0.06, 0.02, 0.74]),
        "card1": 1000 + card,
        "card2": np.where(card % 9 == 0, np.nan, 100.0 + card),
        "card3": 150.0,
        "card4": np.where(card % 2 == 0, "visa", "mastercard"),
        "card5": np.where(card % 13 == 0, np.nan, 226.0),
        "card6": np.where(card % 3 == 0, "credit", "debit"),
        "addr1": np.where(card % 7 == 0, np.nan, 200.0 + card % 5),
        "addr2": 87.0,
        "dist1": np.where(rng.random(N_ROWS) < 0.6, np.nan, rng.integers(0, 300, N_ROWS)),
        "dist2": np.nan,
        "P_emaildomain": np.where(card % 5 == 0, None, "example.com"),
        "R_emaildomain": None,
    }
    cols |= {f"C{i}": rng.poisson(1.0 + i / 5, N_ROWS).astype(float) for i in range(1, 15)}
    cols |= {f"D{i}": rng.integers(0, 200, N_ROWS).astype(float) for i in range(1, 16)}
    cols |= {f"M{i}": rng.choice(["T", "F"], N_ROWS) for i in range(1, 10)}
    cols["M4"] = rng.choice(["M0", "M1", "M2"], N_ROWS)
    cols |= {f"V{i}": np.nan for i in range(1, 340)}
    cols["V1"] = np.round(signal, 4)
    cols["V2"] = np.round(signal + rng.normal(size=N_ROWS), 4)
    transactions = pd.DataFrame(cols)

    has_identity = rng.random(N_ROWS) < 0.25
    n_id = int(has_identity.sum())
    text_ids = {12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38}
    identity: dict[str, object] = {"TransactionID": transactions["TransactionID"][has_identity]}
    for i in range(1, 39):
        values = rng.choice(["Found", "New"], n_id) if i in text_ids else rng.normal(size=n_id)
        identity[f"id_{i:02d}"] = values if i in text_ids else np.round(values, 3)
    identity["DeviceType"] = rng.choice(["desktop", "mobile"], n_id)
    identity["DeviceInfo"] = "Synthetic Device"
    return transactions, pd.DataFrame(identity)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    transactions, identity = build_fixture()
    transactions.to_csv(OUT_DIR / "train_transaction.csv", index=False, lineterminator="\n")
    identity.to_csv(OUT_DIR / "train_identity.csv", index=False, lineterminator="\n")
    print(f"Synthetic fixture: {len(transactions)} transactions, {len(identity)} identities")


if __name__ == "__main__":
    main()
