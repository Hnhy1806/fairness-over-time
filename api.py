"""FastAPI backend mirroring the Fairness Over Time Streamlit app.

Loads the 4 frozen 2014 models, SHAP background sample, feature code lookups,
and precomputed results CSVs once at startup, and exposes prediction, SHAP
explanation, what-if counterfactual analysis, metadata, and results endpoints.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.data import (
    BACKGROUND_PATH,
    CI_PATH,
    DRIFT_PATH,
    FIX_PATH,
    LABEL_DRIFT_PATH,
    METRICS_PATH,
    SHAP_PATH,
)
from src.explain import explain
from src.lookups import load_lookups
from src.models import MODEL_INFO, load_models

# Constants matching app/pages/5_Try_a_Profile.py
X_COLS = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "race_eth"]
FEATURE_NAMES = {
    "AGEP": "Age",
    "COW": "Class of worker",
    "SCHL": "Education",
    "MAR": "Marital status",
    "OCCP": "Occupation",
    "POBP": "Place of birth",
    "RELP": "Relationship in household",
    "WKHP": "Hours worked per week",
    "SEX": "Sex",
    "race_eth": "Race/ethnicity",
}
SEX_LABELS = {1.0: "Male", 2.0: "Female"}
RACE_GROUPS = ("Hispanic", "NH White", "NH Black", "NH Asian", "NH Other")
THRESHOLD = 0.5
EXPLAINED_MODELS = ("lr", "xgb")

RESULT_PATHS = {
    "metrics_over_time": METRICS_PATH,
    "ci_over_time": CI_PATH,
    "label_drift": LABEL_DRIFT_PATH,
    "drift_over_time": DRIFT_PATH,
    "shap_over_time": SHAP_PATH,
    "fix_comparison": FIX_PATH,
}


def _compute_defaults(background: pd.DataFrame) -> dict[str, Any]:
    """Match 5_Try_a_Profile.py default(): median for AGEP/WKHP, mode otherwise."""
    defaults: dict[str, Any] = {}
    for col in X_COLS:
        series = background[col]
        if col in ("AGEP", "WKHP"):
            defaults[col] = float(series.median())
        elif col == "race_eth":
            defaults[col] = str(series.mode().iloc[0])
        else:
            defaults[col] = float(series.mode().iloc[0])
    return defaults


def _build_lookup_maps(lookups: pd.DataFrame) -> tuple[dict[str, dict[float, str]], dict[str, list[dict[str, Any]]]]:
    """Build all-code label maps and in_model dropdown options per coded feature."""
    all_labels: dict[str, dict[float, str]] = {}
    model_options: dict[str, list[dict[str, Any]]] = {}
    for feature, group in lookups.groupby("feature"):
        all_labels[feature] = {float(c): str(lbl) for c, lbl in zip(group["code"], group["label"])}
        kept = group[group["in_model"]]
        model_options[feature] = [
            {"code": float(c), "label": str(lbl)}
            for c, lbl in zip(kept["code"], kept["label"])
        ]
    return all_labels, model_options


def _value_label(feature: str, value: Any, all_labels: dict[str, dict[float, str]]) -> str:
    """Readable 'Feature = value' label matching 5_Try_a_Profile.py value_label()."""
    if feature in ("AGEP", "WKHP"):
        return f"{FEATURE_NAMES[feature]} = {float(value):g}"
    if feature == "SEX":
        return f"Sex = {SEX_LABELS[float(value)]}"
    if feature == "race_eth":
        return f"Race/ethnicity = {value}"
    label = all_labels.get(feature, {}).get(float(value), f"code {float(value):g}")
    return f"{FEATURE_NAMES[feature]} = {label}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load frozen models, background sample, lookups, and precomputed CSVs once at startup."""
    models = load_models()
    background = pd.read_csv(BACKGROUND_PATH)
    lookups = load_lookups()
    results = {name: pd.read_csv(path) for name, path in RESULT_PATHS.items()}
    all_labels, model_options = _build_lookup_maps(lookups)

    app.state.models = models
    app.state.background = background
    app.state.lookups = lookups
    app.state.results = results
    app.state.defaults = _compute_defaults(background)
    app.state.all_labels = all_labels
    app.state.model_options = model_options
    yield


app = FastAPI(
    title="Fairness Over Time API",
    description="API backend for the Fairness Over Time Streamlit application.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ProfileRequest(BaseModel):
    """Person profile matching the inputs on the Try a Profile Streamlit page.

    Omitted fields default to the 2014 background median (AGEP, WKHP) or mode.
    """

    AGEP: float | None = Field(default=None, ge=17, le=95, description="Age (17-95)")
    COW: float | None = Field(default=None, description="Class of worker code")
    SCHL: float | None = Field(default=None, description="Education code")
    MAR: float | None = Field(default=None, description="Marital status code")
    OCCP: float | None = Field(default=None, description="Occupation code")
    POBP: float | None = Field(default=None, description="Place of birth code")
    RELP: float | None = Field(default=None, description="Relationship in household code")
    WKHP: float | None = Field(default=None, ge=1, le=99, description="Hours worked per week (1-99)")
    SEX: float | str | None = Field(default=None, description="Sex code (1.0=Male, 2.0=Female)")
    race_eth: Literal["Hispanic", "NH White", "NH Black", "NH Asian", "NH Other"] | None = Field(
        default=None, description="Race/ethnicity group"
    )

    @field_validator("SEX", mode="before")
    @classmethod
    def _parse_sex(cls, v: Any) -> float | None:
        if v is None:
            return None
        if isinstance(v, str):
            norm = v.strip().lower()
            if norm in ("1", "1.0", "male", "m"):
                return 1.0
            if norm in ("2", "2.0", "female", "f"):
                return 2.0
            raise ValueError("SEX must be 1.0 (Male) or 2.0 (Female)")
        try:
            num = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError("SEX must be 1.0 (Male) or 2.0 (Female)") from exc
        if num not in SEX_LABELS:
            raise ValueError("SEX must be 1.0 (Male) or 2.0 (Female)")
        return num


class ModelPrediction(BaseModel):
    key: str
    model: str
    mitigated: bool
    version: str
    score: float
    decision: bool
    label: str


class ShapContribution(BaseModel):
    model: str
    feature: str
    feature_name: str
    label: str
    shap: float
    abs_shap: float
    direction: str


class WhatIfRow(BaseModel):
    sex: str
    sex_code: float
    race_eth: str
    is_actual: bool
    scores: dict[str, float]


class WhatIfResult(BaseModel):
    grid: list[WhatIfRow]
    spread: dict[str, float]


class ProfileResponse(BaseModel):
    input: dict[str, Any]
    threshold: float
    predictions: list[ModelPrediction]
    shap: list[ShapContribution]
    what_if: WhatIfResult


def _resolve_person(payload: ProfileRequest, defaults: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    raw = payload.model_dump()
    resolved = {
        col: (defaults[col] if raw[col] is None else (str(raw[col]) if col == "race_eth" else float(raw[col])))
        for col in X_COLS
    }
    person_df = pd.DataFrame([resolved])[X_COLS]
    return resolved, person_df


def _run_profile_analysis(payload: ProfileRequest) -> ProfileResponse:
    if not hasattr(app.state, "models"):
        raise HTTPException(status_code=503, detail="Models not loaded")

    models = app.state.models
    background = app.state.background
    defaults = app.state.defaults
    all_labels = app.state.all_labels

    resolved, person = _resolve_person(payload, defaults)

    # 1. Predictions across all 4 frozen 2014 models
    predictions: list[ModelPrediction] = []
    for name, pipe in models.items():
        info = MODEL_INFO[name]
        score = float(pipe.predict_proba(person)[:, 1][0])
        decision = score >= THRESHOLD
        predictions.append(
            ModelPrediction(
                key=name,
                model=info["model"],
                mitigated=info["mitigated"],
                version="mitigated" if info["mitigated"] else "unmitigated",
                score=score,
                decision=decision,
                label="> $50K" if decision else "≤ $50K",
            )
        )

    # 2. SHAP contributions for unmitigated LR and XGBoost
    shap_items: list[ShapContribution] = []
    for name in EXPLAINED_MODELS:
        values = explain(models[name], person, background).iloc[0]
        model_label = MODEL_INFO[name]["model"]
        model_rows = []
        for feature, val in values.items():
            shap_val = float(val)
            model_rows.append(
                ShapContribution(
                    model=model_label,
                    feature=feature,
                    feature_name=FEATURE_NAMES[feature],
                    label=_value_label(feature, resolved[feature], all_labels),
                    shap=shap_val,
                    abs_shap=abs(shap_val),
                    direction="Toward > $50K" if shap_val > 0 else "Toward ≤ $50K",
                )
            )
        model_rows.sort(key=lambda r: r.abs_shap, reverse=True)
        shap_items.extend(model_rows)

    # 3. What-if grid over all 10 sex x race/ethnicity combinations
    combos = [(sex_code, sex_label, race_group) for sex_code, sex_label in SEX_LABELS.items() for race_group in RACE_GROUPS]
    variants = pd.concat(
        [person.assign(SEX=sex_code, race_eth=race_group) for sex_code, _, race_group in combos],
        ignore_index=True,
    )
    score_columns: dict[str, list[float]] = {}
    for name, pipe in models.items():
        info = MODEL_INFO[name]
        col_name = f"{info['model']} {'mitigated' if info['mitigated'] else 'unmitigated'}"
        score_columns[col_name] = [float(s) for s in pipe.predict_proba(variants)[:, 1]]

    grid: list[WhatIfRow] = []
    for idx, (sex_code, sex_label, race_group) in enumerate(combos):
        grid.append(
            WhatIfRow(
                sex=sex_label,
                sex_code=sex_code,
                race_eth=race_group,
                is_actual=(sex_code == resolved["SEX"] and race_group == resolved["race_eth"]),
                scores={col_name: vals[idx] for col_name, vals in score_columns.items()},
            )
        )

    spread = {col_name: max(vals) - min(vals) for col_name, vals in score_columns.items()}

    return ProfileResponse(
        input=resolved,
        threshold=THRESHOLD,
        predictions=predictions,
        shap=shap_items,
        what_if=WhatIfResult(grid=grid, spread=spread),
    )


@app.get("/health")
def health() -> dict[str, Any]:
    """Return startup readiness and loaded artifact counts."""
    models = getattr(app.state, "models", None)
    background = getattr(app.state, "background", None)
    lookups = getattr(app.state, "lookups", None)
    results = getattr(app.state, "results", None)
    if models is None or background is None or lookups is None or results is None:
        raise HTTPException(status_code=503, detail="Startup assets are not loaded")
    return {
        "status": "ok",
        "models_loaded": list(models.keys()),
        "background_rows": int(len(background)),
        "lookup_rows": int(len(lookups)),
        "results_loaded": list(results.keys()),
    }


@app.get("/options")
def get_options() -> dict[str, Any]:
    """Return input labels, defaults, and coded options matching Try a Profile."""
    if not hasattr(app.state, "model_options"):
        raise HTTPException(status_code=503, detail="Options not loaded")
    return {
        "feature_names": FEATURE_NAMES,
        "sex_labels": {str(k): v for k, v in SEX_LABELS.items()},
        "race_groups": list(RACE_GROUPS),
        "threshold": THRESHOLD,
        "defaults": app.state.defaults,
        "options": app.state.model_options,
    }


@app.post("/predict", response_model=ProfileResponse)
def predict(payload: ProfileRequest) -> ProfileResponse:
    """Predict > $50K, SHAP contributions, and sex x race/eth what-if grid for a profile."""
    return _run_profile_analysis(payload)


@app.post("/analyze", response_model=ProfileResponse)
def analyze(payload: ProfileRequest) -> ProfileResponse:
    """Alias for /predict returning predictions, SHAP explanations, and what-if analysis."""
    return _run_profile_analysis(payload)


@app.get("/results/{dataset}")
def get_results(
    dataset: Literal[
        "metrics_over_time",
        "ci_over_time",
        "label_drift",
        "drift_over_time",
        "shap_over_time",
        "fix_comparison",
    ],
    year: int | None = Query(default=None),
    model: str | None = Query(default=None),
    mitigated: bool | None = Query(default=None),
    attribute: str | None = Query(default=None),
    metric: str | None = Query(default=None),
    strategy: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return precomputed Streamlit dashboard CSV rows with optional filters."""
    results = getattr(app.state, "results", None)
    if results is None:
        raise HTTPException(status_code=503, detail="Results not loaded")

    df = results[dataset]
    filters = {
        "year": year,
        "model": model,
        "mitigated": mitigated,
        "attribute": attribute,
        "metric": metric,
        "strategy": strategy,
    }
    for col, val in filters.items():
        if val is not None and col in df.columns:
            df = df[df[col] == val]

    return {
        "dataset": dataset,
        "count": int(len(df)),
        "rows": df.to_dict(orient="records"),
    }
