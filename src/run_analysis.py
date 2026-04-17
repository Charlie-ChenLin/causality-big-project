from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from statsmodels.sandbox.regression.gmm import IV2SLS


SEED = 20260417
CHUNKSIZE = 1_000_000
SAMPLE_FRAC = 0.15
REGRESSION_SAMPLE_N = 1_000_000

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "criteo-research-uplift-v2.1.csv.gz"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
INTERMEDIATE_DIR = OUTPUT_DIR / "intermediate"

FEATURE_COLS = [f"f{i}" for i in range(12)]
BIN_COLS = ["treatment", "conversion", "visit", "exposure"]
USE_COLS = FEATURE_COLS + BIN_COLS
OUTCOMES = ["visit", "conversion"]


@dataclass
class DiffInMeansResult:
    outcome: str
    control_mean: float
    treatment_mean: float
    ate: float
    relative_lift_pct: float
    se: float
    z_value: float
    p_value: float
    ci_low: float
    ci_high: float


@dataclass
class WaldIVResult:
    outcome: str
    reduced_form: float
    first_stage: float
    late: float
    se: float
    z_value: float
    p_value: float
    ci_low: float
    ci_high: float


def ensure_dirs() -> None:
    for path in [OUTPUT_DIR, FIGURE_DIR, TABLE_DIR, INTERMEDIATE_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def z_test(diff: float, se: float) -> tuple[float, float, float, float]:
    z_value = diff / se if se else np.nan
    p_value = 2 * (1 - norm.cdf(abs(z_value))) if np.isfinite(z_value) else np.nan
    ci_low = diff - 1.96 * se
    ci_high = diff + 1.96 * se
    return z_value, p_value, ci_low, ci_high


def compute_diff_in_means(
    outcome: str,
    group_count: Dict[int, int],
    group_sum: Dict[str, Dict[int, float]],
) -> DiffInMeansResult:
    p0 = group_sum[outcome][0] / group_count[0]
    p1 = group_sum[outcome][1] / group_count[1]
    diff = p1 - p0
    se = np.sqrt(p1 * (1 - p1) / group_count[1] + p0 * (1 - p0) / group_count[0])
    z_value, p_value, ci_low, ci_high = z_test(diff, se)
    relative_lift = diff / p0 * 100 if p0 else np.nan
    return DiffInMeansResult(
        outcome=outcome,
        control_mean=p0,
        treatment_mean=p1,
        ate=diff,
        relative_lift_pct=relative_lift,
        se=se,
        z_value=z_value,
        p_value=p_value,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def compute_wald_iv(
    outcome: str,
    group_count: Dict[int, int],
    group_sum: Dict[str, Dict[int, float]],
    group_sum_joint: Dict[str, Dict[int, float]],
) -> WaldIVResult:
    y0 = group_sum[outcome][0] / group_count[0]
    y1 = group_sum[outcome][1] / group_count[1]
    d0 = group_sum["exposure"][0] / group_count[0]
    d1 = group_sum["exposure"][1] / group_count[1]
    dy = y1 - y0
    dd = d1 - d0
    late = dy / dd

    var_dy = y1 * (1 - y1) / group_count[1] + y0 * (1 - y0) / group_count[0]
    var_dd = d1 * (1 - d1) / group_count[1] + d0 * (1 - d0) / group_count[0]

    cov_y1d1 = group_sum_joint[outcome][1] / group_count[1] - y1 * d1
    cov_y0d0 = group_sum_joint[outcome][0] / group_count[0] - y0 * d0
    cov_dy_dd = cov_y1d1 / group_count[1] + cov_y0d0 / group_count[0]

    gradient = np.array([1.0 / dd, -dy / (dd**2)])
    cov_matrix = np.array([[var_dy, cov_dy_dd], [cov_dy_dd, var_dd]])
    var_late = float(gradient @ cov_matrix @ gradient.T)
    se = np.sqrt(var_late)
    z_value, p_value, ci_low, ci_high = z_test(late, se)
    return WaldIVResult(
        outcome=outcome,
        reduced_form=dy,
        first_stage=dd,
        late=late,
        se=se,
        z_value=z_value,
        p_value=p_value,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def stream_full_data() -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(SEED)
    sample_parts: List[pd.DataFrame] = []

    total_rows = 0
    missing_counts = {col: 0 for col in USE_COLS}
    group_count = {0: 0, 1: 0}
    group_sum = {col: {0: 0.0, 1: 0.0} for col in ["conversion", "visit", "exposure"]}
    group_sum_joint = {col: {0: 0.0, 1: 0.0} for col in OUTCOMES}
    feature_sum = {g: np.zeros(len(FEATURE_COLS), dtype=np.float64) for g in [0, 1]}
    feature_sq_sum = {g: np.zeros(len(FEATURE_COLS), dtype=np.float64) for g in [0, 1]}

    for idx, chunk in enumerate(pd.read_csv(DATA_PATH, usecols=USE_COLS, chunksize=CHUNKSIZE)):
        total_rows += len(chunk)

        for col in FEATURE_COLS:
            chunk[col] = chunk[col].astype("float32")
        for col in BIN_COLS:
            chunk[col] = chunk[col].astype("int8")

        for col in USE_COLS:
            missing_counts[col] += int(chunk[col].isna().sum())

        for group in [0, 1]:
            sub = chunk.loc[chunk["treatment"] == group]
            group_count[group] += len(sub)
            if len(sub) == 0:
                continue

            for outcome in ["conversion", "visit", "exposure"]:
                group_sum[outcome][group] += float(sub[outcome].sum())

            for outcome in OUTCOMES:
                group_sum_joint[outcome][group] += float((sub[outcome] * sub["exposure"]).sum())

            vals = sub[FEATURE_COLS].astype("float64").to_numpy()
            feature_sum[group] += vals.sum(axis=0)
            feature_sq_sum[group] += (vals * vals).sum(axis=0)

        sample_mask = rng.random(len(chunk)) < SAMPLE_FRAC
        sampled = chunk.loc[sample_mask].copy()
        if not sampled.empty:
            sample_parts.append(sampled)

        print(f"processed chunk {idx + 1}, rows={total_rows:,}")

    sample_df = pd.concat(sample_parts, ignore_index=True)
    sample_df.to_parquet(INTERMEDIATE_DIR / "analysis_sample.parquet", index=False)

    balance_rows = []
    for j, feature in enumerate(FEATURE_COLS):
        mean0 = feature_sum[0][j] / group_count[0]
        mean1 = feature_sum[1][j] / group_count[1]
        var0 = feature_sq_sum[0][j] / group_count[0] - mean0**2
        var1 = feature_sq_sum[1][j] / group_count[1] - mean1**2
        pooled_sd = np.sqrt(0.5 * (var0 + var1))
        smd = (mean1 - mean0) / pooled_sd if pooled_sd else 0.0
        balance_rows.append(
            {
                "feature": feature,
                "control_mean": mean0,
                "treatment_mean": mean1,
                "standardized_mean_difference": smd,
                "abs_smd": abs(smd),
            }
        )

    group_summary = []
    for group in [0, 1]:
        row = {"treatment_group": group, "n": group_count[group]}
        for col in ["visit", "conversion", "exposure"]:
            row[f"{col}_rate"] = group_sum[col][group] / group_count[group]
        group_summary.append(row)

    diff_results = [asdict(compute_diff_in_means(outcome, group_count, group_sum)) for outcome in OUTCOMES]
    iv_results = [
        asdict(compute_wald_iv(outcome, group_count, group_sum, group_sum_joint))
        for outcome in OUTCOMES
    ]

    summary = {
        "n_rows": total_rows,
        "sample_n": int(len(sample_df)),
        "sample_frac": SAMPLE_FRAC,
        "missing_counts": missing_counts,
        "group_count": group_count,
        "group_summary": group_summary,
        "diff_in_means": diff_results,
        "wald_iv": iv_results,
        "max_abs_smd": max(row["abs_smd"] for row in balance_rows),
        "balance_rows": balance_rows,
    }
    return sample_df, summary


def fit_adjusted_models(sample_df: pd.DataFrame) -> dict:
    if len(sample_df) > REGRESSION_SAMPLE_N:
        regression_df = sample_df.sample(n=REGRESSION_SAMPLE_N, random_state=SEED).copy()
    else:
        regression_df = sample_df.copy()

    x_base = regression_df[["treatment"] + FEATURE_COLS].astype("float64")
    x_base = sm.add_constant(x_base, has_constant="add")

    regression_results = []
    for outcome in OUTCOMES:
        model = sm.OLS(regression_df[outcome].astype("float64"), x_base).fit(cov_type="HC1")
        regression_results.append(
            {
                "outcome": outcome,
                "coef_treatment": float(model.params["treatment"]),
                "se_treatment": float(model.bse["treatment"]),
                "p_value_treatment": float(model.pvalues["treatment"]),
                "ci_low": float(model.conf_int().loc["treatment", 0]),
                "ci_high": float(model.conf_int().loc["treatment", 1]),
                "n_obs": int(model.nobs),
                "r_squared": float(model.rsquared),
            }
        )

    exog = sm.add_constant(regression_df[["exposure"] + FEATURE_COLS].astype("float64"), has_constant="add")
    instruments = sm.add_constant(
        regression_df[["treatment"] + FEATURE_COLS].astype("float64"), has_constant="add"
    )
    iv_rows = []
    first_stage_rows = []
    first_stage_exog = sm.add_constant(
        regression_df[["treatment"] + FEATURE_COLS].astype("float64"), has_constant="add"
    )
    first_stage = sm.OLS(regression_df["exposure"].astype("float64"), first_stage_exog).fit(cov_type="HC1")
    first_stage_rows.append(
        {
            "coef_treatment": float(first_stage.params["treatment"]),
            "se_treatment": float(first_stage.bse["treatment"]),
            "p_value_treatment": float(first_stage.pvalues["treatment"]),
            "f_statistic_treatment": float(first_stage.tvalues["treatment"] ** 2),
        }
    )

    for outcome in OUTCOMES:
        iv_model = IV2SLS(regression_df[outcome].astype("float64"), exog, instruments).fit()
        conf_int = iv_model.conf_int()
        iv_rows.append(
            {
                "outcome": outcome,
                "coef_exposure": float(iv_model.params.iloc[1]),
                "se_exposure": float(iv_model.bse.iloc[1]),
                "p_value_exposure": float(iv_model.pvalues.iloc[1]),
                "ci_low": float(conf_int.iloc[1, 0]),
                "ci_high": float(conf_int.iloc[1, 1]),
                "n_obs": int(iv_model.nobs),
            }
        )

    return {
        "regression_sample_n": int(len(regression_df)),
        "adjusted_ols": regression_results,
        "sample_iv2sls": iv_rows,
        "first_stage": first_stage_rows,
    }


def run_heterogeneity(sample_df: pd.DataFrame) -> dict:
    train_df = sample_df.loc[sample_df["treatment"] == 0].copy()
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(train_df[FEATURE_COLS], train_df["conversion"])

    hetero_df = sample_df.copy()
    hetero_df["baseline_score"] = model.predict_proba(hetero_df[FEATURE_COLS])[:, 1]
    hetero_df["risk_decile"] = pd.qcut(
        hetero_df["baseline_score"], q=10, labels=False, duplicates="drop"
    ) + 1

    rows = []
    for decile, sub in hetero_df.groupby("risk_decile", sort=True):
        treat = sub.loc[sub["treatment"] == 1, "conversion"]
        control = sub.loc[sub["treatment"] == 0, "conversion"]
        diff = treat.mean() - control.mean()
        rows.append(
            {
                "risk_decile": int(decile),
                "n": int(len(sub)),
                "treated_n": int((sub["treatment"] == 1).sum()),
                "control_n": int((sub["treatment"] == 0).sum()),
                "avg_baseline_score": float(sub["baseline_score"].mean()),
                "treatment_mean": float(treat.mean()),
                "control_mean": float(control.mean()),
                "itt_conversion": float(diff),
            }
        )

    rows = sorted(rows, key=lambda x: x["risk_decile"])
    return {
        "heterogeneity_rows": rows,
        "logistic_intercept": float(model.intercept_[0]),
        "logistic_coefficients": {
            feature: float(coef) for feature, coef in zip(FEATURE_COLS, model.coef_[0], strict=True)
        },
    }


def write_outputs(summary: dict, model_results: dict, heterogeneity: dict) -> None:
    balance_df = pd.DataFrame(summary["balance_rows"]).sort_values("abs_smd", ascending=False)
    balance_df.to_csv(TABLE_DIR / "balance_table.csv", index=False)

    pd.DataFrame(summary["group_summary"]).to_csv(TABLE_DIR / "group_summary.csv", index=False)
    pd.DataFrame(summary["diff_in_means"]).to_csv(TABLE_DIR / "diff_in_means.csv", index=False)
    pd.DataFrame(summary["wald_iv"]).to_csv(TABLE_DIR / "wald_iv.csv", index=False)
    pd.DataFrame(model_results["adjusted_ols"]).to_csv(TABLE_DIR / "adjusted_ols.csv", index=False)
    pd.DataFrame(model_results["sample_iv2sls"]).to_csv(TABLE_DIR / "sample_iv2sls.csv", index=False)
    pd.DataFrame(model_results["first_stage"]).to_csv(TABLE_DIR / "first_stage.csv", index=False)
    pd.DataFrame(heterogeneity["heterogeneity_rows"]).to_csv(
        TABLE_DIR / "heterogeneity_by_risk_decile.csv", index=False
    )

    full_summary = {
        "summary": summary,
        "model_results": model_results,
        "heterogeneity": heterogeneity,
    }
    with (OUTPUT_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)


def plot_balance(balance_df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    sns.barplot(data=balance_df, x="feature", y="abs_smd", color="#4C72B0")
    plt.axhline(0.1, color="#C44E52", linestyle="--", linewidth=1.2, label="SMD = 0.1")
    plt.ylabel("Absolute standardized mean difference")
    plt.xlabel("")
    plt.title("Covariate balance by randomized assignment")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "balance_smd.png", dpi=200)
    plt.close()


def plot_effects(diff_df: pd.DataFrame, iv_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.barplot(data=diff_df, x="outcome", y="ate", ax=axes[0], color="#55A868")
    axes[0].set_title("ITT estimates")
    axes[0].set_ylabel("Absolute effect")
    axes[0].set_xlabel("")

    sns.barplot(data=iv_df, x="outcome", y="late", ax=axes[1], color="#8172B2")
    axes[1].set_title("IV / LATE estimates")
    axes[1].set_ylabel("Absolute effect")
    axes[1].set_xlabel("")

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "effect_estimates.png", dpi=200)
    plt.close()


def plot_heterogeneity(heterogeneity_df: pd.DataFrame) -> None:
    plt.figure(figsize=(8.5, 4.8))
    sns.lineplot(
        data=heterogeneity_df,
        x="risk_decile",
        y="itt_conversion",
        marker="o",
        linewidth=2,
        color="#C44E52",
    )
    plt.xticks(range(1, int(heterogeneity_df["risk_decile"].max()) + 1))
    plt.ylabel("ITT on conversion")
    plt.xlabel("Baseline conversion risk decile")
    plt.title("Heterogeneous conversion effects by baseline risk")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "heterogeneity_conversion.png", dpi=200)
    plt.close()


def make_figures(summary: dict, heterogeneity: dict) -> None:
    balance_df = pd.DataFrame(summary["balance_rows"]).sort_values("abs_smd", ascending=False)
    diff_df = pd.DataFrame(summary["diff_in_means"])
    iv_df = pd.DataFrame(summary["wald_iv"])
    heterogeneity_df = pd.DataFrame(heterogeneity["heterogeneity_rows"])

    plot_balance(balance_df)
    plot_effects(diff_df, iv_df)
    plot_heterogeneity(heterogeneity_df)


def main() -> None:
    ensure_dirs()
    sample_df, summary = stream_full_data()
    model_results = fit_adjusted_models(sample_df)
    heterogeneity = run_heterogeneity(sample_df)
    write_outputs(summary, model_results, heterogeneity)
    make_figures(summary, heterogeneity)
    print("Analysis finished. Results saved to outputs/.")


if __name__ == "__main__":
    sns.set_theme(style="whitegrid")
    main()
