"""Request and response models for the scoring API."""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, FiniteFloat

from shiftguard import config

MAX_BATCH = 1_000


def _known_budget(value: float) -> float:
    if value not in config.HEADLINE_BUDGETS:
        raise ValueError(f"budget must be one of {list(config.HEADLINE_BUDGETS)}")
    return value


Budget = Annotated[float, AfterValidator(_known_budget)]


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1, max_length=64)
    amount: FiniteFloat = Field(gt=0, le=1_000_000, description="Transaction amount in USD")
    features: dict[str, FiniteFloat | str | None] = Field(
        default_factory=dict,
        description="Feature-mart columns, including past-only velocity features. "
        "Anything left out is treated as missing.",
    )


class ScoreRequest(Transaction):
    budget: Budget = config.PRIMARY_BUDGET


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transactions: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH)
    budget: Budget = config.PRIMARY_BUDGET


class ScoreResponse(BaseModel):
    transaction_id: str
    action: str
    fraud_probability: float
    probability_low: float
    probability_high: float
    raw_score: float
    block_threshold: float
    value_of_review_usd: float
    conformal_set: list[int]
    n_features_supplied: int
    synthetic_model: bool


class BatchResponse(BaseModel):
    budget: float
    review_capacity: int
    n_escalated: int
    synthetic_model: bool
    results: list[ScoreResponse]


class HealthResponse(BaseModel):
    status: str
    version: str
    demo_mode: bool
    synthetic_model: bool
    n_model_features: int


class DriftResponse(BaseModel):
    offline_evaluation_source: str
    offline_evaluation: list[dict]
    live: dict
