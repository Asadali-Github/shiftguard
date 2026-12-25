"""Serving bundle: everything needed to score a transaction, saved as plain files (no pickle)."""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from shiftguard import config, policy
from shiftguard.calibration import VennAbersCalibrator
from shiftguard.conformal import ConformalClassifier
from shiftguard.data import CategoryEncoder

ACTION_NAMES = {
    policy.APPROVE: "AUTO_APPROVE",
    policy.BLOCK: "AUTO_BLOCK",
    policy.ESCALATE: "ESCALATE_TO_ANALYST",
}


def online_review_cutoff(p, amount, window, budget: float, block_multiplier: float) -> float:
    """Value of review a single transaction must exceed to use a scarce review slot.

    One transaction cannot be ranked against a week it has not seen, so the cut-off is the median
    weekly K-th highest value of review on OOT Validation. Batches use exact ranking instead.
    """
    value = policy.value_of_review(p, amount, block_multiplier)
    cutoffs = []
    for w in np.unique(window):
        ranked = np.sort(value[window == w])[::-1]
        capacity = int(np.floor(budget * len(ranked) + 1e-9))
        cutoffs.append(max(ranked[capacity - 1], 0.0) if capacity else float("inf"))
    return float(np.median(cutoffs))


@dataclass
class ServingBundle:
    model: lgb.Booster
    encoder: CategoryEncoder
    features: list[str]
    calibrator: VennAbersCalibrator
    conformal: ConformalClassifier
    policies: dict[float, dict[str, float]]
    score_reference: np.ndarray
    synthetic: bool

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        text = self.model.model_to_string(num_iteration=self.model.best_iteration)
        (folder / "model.txt").write_text(text, encoding="utf-8", newline="\n")
        va = self.calibrator.model_
        np.savez_compressed(
            folder / "calibration.npz",
            va_p0=va.p0_,
            va_p1=va.p1_,
            va_c=va.c_,
            score_reference=self.score_reference,
            conformal_quantiles=self.conformal.quantiles_,
        )
        info = {
            "synthetic": self.synthetic,
            "conformal_alpha": self.conformal.alpha,
            "policies": {str(b): p for b, p in self.policies.items()},
            "features": self.features,
            "category_levels": self.encoder.levels,
        }
        text = json.dumps(info, indent=1) + "\n"
        (folder / "bundle.json").write_text(text, encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, folder: Path) -> "ServingBundle":
        info = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
        with np.load(folder / "calibration.npz", allow_pickle=False) as arrays:
            calibrator = VennAbersCalibrator.from_arrays(
                arrays["va_p0"], arrays["va_p1"], arrays["va_c"]
            )
            conformal = ConformalClassifier(info["conformal_alpha"], mondrian=True)
            conformal.quantiles_ = arrays["conformal_quantiles"]
            reference = arrays["score_reference"]
        model_text = (folder / "model.txt").read_text(encoding="utf-8")
        return cls(
            model=lgb.Booster(model_str=model_text),
            encoder=CategoryEncoder(levels=info["category_levels"]),
            features=info["features"],
            calibrator=calibrator,
            conformal=conformal,
            policies={float(b): p for b, p in info["policies"].items()},
            score_reference=reference,
            synthetic=info["synthetic"],
        )

    def _raw_scores(self, features: list[dict], amount: np.ndarray) -> np.ndarray:
        columns = {}
        for name in self.features:
            values = [row.get(name) for row in features]
            if name in self.encoder.levels:
                columns[name] = pd.Series(values, dtype="object")
            else:
                columns[name] = pd.Series(values, dtype="float64").astype("float32")
        columns["transaction_amt"] = pd.Series(amount).astype("float32")
        encoded = self.encoder.transform(pd.DataFrame(columns), self.features)
        return self.model.predict(encoded, num_threads=2)

    def score(
        self, features: list[dict], amount: np.ndarray, budget: float, batch: bool
    ) -> list[dict]:
        """Return one result dict per transaction.

        `batch=True` ranks the batch and never escalates more than floor(budget * n) rows.
        `batch=False` compares each transaction with the online review cut-off.
        """
        settings = self.policies[budget]
        multiplier = settings["block_multiplier"]
        raw = self._raw_scores(features, amount)
        va = self.calibrator.predict_interval(raw)
        value = policy.value_of_review(va.p, amount, multiplier)
        capacity = budget if batch else 0.0
        actions = policy.decide(va.p, amount, np.zeros(len(raw)), capacity, multiplier)
        if not batch:
            actions[value > settings["online_review_cutoff"]] = policy.ESCALATE
        sets = self.conformal.predict_set(raw)
        threshold = multiplier * policy.break_even_probability(amount)
        return [
            {
                "action": ACTION_NAMES[int(actions[i])],
                "fraud_probability": float(va.p[i]),
                "probability_low": float(va.p0[i]),
                "probability_high": float(va.p1[i]),
                "raw_score": float(raw[i]),
                "block_threshold": float(threshold[i]),
                "value_of_review_usd": float(value[i]),
                "conformal_set": [label for label in (0, 1) if sets[i, label]],
            }
            for i in range(len(raw))
        ]


def policy_settings(p, amount, window, multipliers: dict[float, float]) -> dict:
    """Policy settings per headline budget, from OOT Validation rows only."""
    return {
        budget: {
            "block_multiplier": multipliers[budget],
            "online_review_cutoff": online_review_cutoff(
                p, amount, window, budget, multipliers[budget]
            ),
        }
        for budget in config.HEADLINE_BUDGETS
    }
