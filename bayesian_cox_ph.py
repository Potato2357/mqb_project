from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

RANDOM_SEED = 12345

# I just don't like Jupiter notebooks :P    - Selena
# The comments describe what we're doing.


# RFS is divided into equal-width intervals; the baseline hazard is constant
# within each interval.
TIME_COL = "RFS"
EVENT_COL = "rec_label"
INTERVAL_LENGTH = 0.5

# These continuous covariates are standardized so their coefficients describe
# a one-standard-deviation change, on a scale comparable to binary predictors.
CONTINUOUS_COLS = ("age", "thickness")

# Histology and broad-stage fields describe category encodings in the CSV.
HISTOLOGY_COLS = ("SSM", "Nodular", "Acral", "NOS")
STAGE_COLS = ("StageI", "StageII", "StageIII")

# Regression covariates in eta_i = x_i beta. Stage IA is the implicit stage
# reference because it has zeroes for all the stage indicators listed here.
ALL_PREDICTOR_COLS = (
    "gender",
    "age",
    "fam hist of MM",
    "thickness",
    "ulceration",
    "Stage IB",
    "Stage IIA",
    "Stage IIB",
    "Stage IIC",
    "StageIII",
    "SSM", 
    "Nodular",
    "Acral",
    "NOS",
)

STAGEI_PREDICTOR_COLS = (
    "gender",
    "age",
    "fam hist of MM",
    "thickness",
    "ulceration",
    "Stage IB",
    "SSM", 
    "Nodular",
    "Acral",
    "NOS",
)


def _prepare_data(
    patient_data: pd.DataFrame, predictor_cols: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    # Each row contributes its observed follow-up time and event indicator:
    # 1 means recurrence was observed; 0 means right-censored at that time.
    times = patient_data[TIME_COL].to_numpy(dtype=float)
    event_values = patient_data[EVENT_COL].to_numpy(dtype=float)
    events = event_values.astype(int)

    # Rows with no histology flag are represented as a separate category.
    histology = patient_data.loc[:, HISTOLOGY_COLS].to_numpy(dtype=float)

    # Build the patient-by-predictor matrix used in the linear predictor.
    design = patient_data.loc[:, predictor_cols].astype(float).copy()
    # design["histology_unclassified"] = (histology.sum(axis=1) == 0).astype(float)

    # Standardize continuous columns, then center every column. Centering shifts
    # the baseline hazard to the average covariate profile without changing
    # coefficient contrasts or hazard ratios.
    for column in CONTINUOUS_COLS:
        scale = design[column].std(ddof=0)
        design[column] = (design[column] - design[column].mean()) / scale
    design = design - design.mean()

    # Return arrays for the model and column labels for posterior reporting.
    matrix = design.to_numpy(dtype=float)

    return matrix, times, events, tuple(design.columns)


def _make_piecewise_data(
    times: np.ndarray, events: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Construct equal-width baseline-hazard intervals covering all follow-up.
    n_intervals = int(np.ceil(times.max() / INTERVAL_LENGTH))
    interval_starts = np.arange(n_intervals, dtype=float) * INTERVAL_LENGTH
    interval_ends = interval_starts + INTERVAL_LENGTH

    # exposure[i, j] is the amount of time patient i was at risk in interval j:
    # the overlap of interval j with [0, observed follow-up time].
    exposure = np.clip(
        np.minimum(times[:, None], interval_ends[None, :])
        - interval_starts[None, :],
        0,
        INTERVAL_LENGTH,
    )

    # Place each observed recurrence in the interval containing its event time.
    # Censored patients have event indicator zero, so they contribute exposure
    # to the likelihood but no event count.
    last_interval = np.searchsorted(interval_ends, times, side="left")
    observed_events = np.zeros_like(exposure)
    observed_events[np.arange(times.size), last_interval] = events

    # Interval starts label the piecewise baseline-hazard parameters.
    return exposure, observed_events, interval_starts


def fit_bayesian_cox_model(
    patient_data: pd.DataFrame,
    predictor_cols: tuple[str, ...],
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
) -> tuple[pm.Model, az.InferenceData]:
    """Fit a piecewise-exponential Bayesian Cox model to right-censored data."""
    # Prepare covariates and expand each patient's follow-up into interval-level
    # event counts and person-time exposures.
    design, times, events, predictor_cols = _prepare_data(patient_data, predictor_cols)
    exposure, observed_events, interval_starts = _make_piecewise_data(times, events)

    # Coordinates attach patient, predictor, and time-interval labels to results.
    coords = {
        "patient": np.arange(len(patient_data)),
        "predictor": predictor_cols,
        "interval": interval_starts,
    }
    with pm.Model(coords=coords) as model:
        design_matrix = pm.Data(
            "design_matrix", design, dims=("patient", "predictor")
        )
        exposure_data = pm.Data(
            "exposure", exposure, dims=("patient", "interval")
        )

        # beta gives log hazard ratios; Normal priors regularize estimates.
        beta = pm.Normal("beta", mu=0, sigma=1.5, dims="predictor")

        # Each interval has its own positive baseline hazard, allowing the
        # underlying recurrence rate to vary over time independently of X.
        baseline_hazard = pm.LogNormal(
            "baseline_hazard",
            mu=np.log(0.05),
            sigma=1.5,
            dims="interval",
        )

        # Cox proportional hazards structure:
        # h_i(t in interval j) = h_0j * exp(x_i beta).
        relative_risk = pt.exp(pt.dot(design_matrix, beta))
        hazard = relative_risk[:, None] * baseline_hazard[None, :]

        # Under a piecewise-constant hazard, expected interval events equal
        # person-time exposure multiplied by the hazard in that interval.
        expected_events = exposure_data * hazard

        # The Poisson log-likelihood for these counts and exposures is the
        # piecewise-exponential survival likelihood (up to data-only constants).
        pm.Poisson(
            "observed_events",
            mu=expected_events,
            observed=observed_events,
            dims=("patient", "interval"),
        )

        # Draw posterior samples for log hazard ratios and baseline hazards.
        inference_data = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=0.95,
            random_seed=RANDOM_SEED,
            return_inferencedata=True,
        )

    return model, inference_data


def summarize_hazard_ratios(
    inference_data: az.InferenceData, predictor_cols: tuple[str, ...]
) -> pd.DataFrame:
    # Flatten chain and draw dimensions, then exponentiate beta because
    # exp(beta_k) is the hazard ratio for a one-unit change in predictor k.
    beta_draws = (
        inference_data.posterior["beta"]
        .transpose("chain", "draw", "predictor")
        .values.reshape(-1, len(predictor_cols))
    )
    hazard_ratios = np.exp(beta_draws)

    # Report the posterior median and equal-tailed 95% credible interval.
    return pd.DataFrame(
        {
            "median": np.quantile(hazard_ratios, 0.5, axis=0),
            "95% CrI lower": np.quantile(hazard_ratios, 0.025, axis=0),
            "95% CrI upper": np.quantile(hazard_ratios, 0.975, axis=0),
        },
        index=predictor_cols,
    )


def summary_plots(
    patient_data: pd.DataFrame,
    predictor_cols: tuple[str, ...],
    inference_data: az.InferenceData,
    output_dir: str | Path | None = None,
    tag: str | None = None
) -> tuple[Path, ...]:
    """Create and save posterior, hazard, survival, and fit-diagnostic plots."""
    plot_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).with_name("cox_ph_plots")
    )
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    _, times, events, _ = _prepare_data(patient_data, predictor_cols)
    # design, times, events, _ = _prepare_data(patient_data)
    # exposure, observed_event_matrix, _ = _make_piecewise_data(times, events)

    def save_figure(fig: plt.Figure, filename: str) -> None:
        path = plot_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(path)

    posterior = inference_data.posterior
    predictor_cols = tuple(str(name) for name in posterior.coords["predictor"].values)
    interval_starts = posterior.coords["interval"].values.astype(float)
    n_predictors = len(predictor_cols)
    n_intervals = len(interval_starts)

    beta_draws = (
        posterior["beta"]
        .transpose("chain", "draw", "predictor")
        .values.reshape(-1, n_predictors)
    )
    baseline_draws = (
        posterior["baseline_hazard"]
        .transpose("chain", "draw", "interval")
        .values.reshape(-1, n_intervals)
    )

    # Trace plots show sampling behavior and mixing across posterior chains.
    # az.plot_trace(
    #     inference_data,
    #     var_names=["beta"],
    #     compact=False,
    #     figsize=(14, max(8, n_predictors * 2)),
    #     show=False,
    # )
    # save_figure(plt.gcf(), f"trace_log_hazard_ratios{f'_{tag}' if tag else ''}.png")

    # az.plot_trace(
    #     inference_data,
    #     var_names=["baseline_hazard"],
    #     compact=False,
    #     figsize=(14, max(8, n_intervals * 1.2)),
    #     show=False,
    # )
    # save_figure(plt.gcf(), f"trace_baseline_hazard{f'_{tag}' if tag else ''}.png")

    # Posterior densities show uncertainty in the log hazard ratios; zero is
    # the no-effect value on this scale.
    az.plot_posterior(
        inference_data,
        var_names=["beta"],
        hdi_prob=0.95,
        ref_val=0,
        figsize=(14, 10),
        show=False,
    )
    save_figure(plt.gcf(), f"posterior_log_hazard_ratios{f'_{tag}' if tag else ''}.png")

    # Exponentiated coefficients are hazard ratios; 1 is the no-effect value.
    hr_summary = summarize_hazard_ratios(inference_data, predictor_cols)
    figure, axis = plt.subplots(figsize=(10, max(5, 0.4 * n_predictors)))
    positions = np.arange(n_predictors)
    medians = hr_summary["median"].to_numpy()
    lower = hr_summary["95% CrI lower"].to_numpy()
    upper = hr_summary["95% CrI upper"].to_numpy()
    axis.errorbar(
        medians,
        positions,
        xerr=np.vstack((medians - lower, upper - medians)),
        fmt="o",
        capsize=3,
    )
    axis.axvline(1, color="black", linestyle="--", linewidth=1)
    axis.set_xscale("log")
    axis.set_yticks(positions, predictor_cols)
    axis.invert_yaxis()
    axis.set_xlabel("Hazard ratio (log scale; points are posterior medians)")
    axis.set_title("Posterior hazard ratios with 95% credible intervals")
    save_figure(figure, f"hazard_ratio_forest{f'_{tag}' if tag else ''}.png")

    # Correlations between coefficient draws can reveal dependencies among
    # estimated effects, including those from related clinical indicators.
    coefficient_correlation = np.corrcoef(beta_draws, rowvar=False)
    figure, axis = plt.subplots(
        figsize=(max(8, 0.55 * n_predictors), max(7, 0.5 * n_predictors))
    )
    image = axis.imshow(coefficient_correlation, vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(np.arange(n_predictors), predictor_cols, rotation=90)
    axis.set_yticks(np.arange(n_predictors), predictor_cols)
    axis.set_title("Posterior correlation of log hazard ratios")
    figure.colorbar(image, ax=axis, label="Posterior correlation")
    save_figure(figure, f"coefficient_correlation{f'_{tag}' if tag else ''}.png")

    # Plot the piecewise baseline hazard and its pointwise posterior interval.
    hazard_quantiles = np.quantile(baseline_draws, [0.025, 0.5, 0.975], axis=0)
    interval_edges = np.append(
        interval_starts, interval_starts[-1] + INTERVAL_LENGTH
    )
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.step(
        interval_edges,
        np.append(hazard_quantiles[1], hazard_quantiles[1, -1]),
        where="post",
        label="Posterior median",
    )
    axis.fill_between(
        interval_edges,
        np.append(hazard_quantiles[0], hazard_quantiles[0, -1]),
        np.append(hazard_quantiles[2], hazard_quantiles[2, -1]),
        step="post",
        alpha=0.25,
        label="95% credible interval",
    )
    axis.set_xlabel("RFS time")
    axis.set_ylabel("Baseline hazard per time unit")
    axis.set_title("Piecewise baseline hazard")
    axis.legend()
    save_figure(figure, f"baseline_hazard{f'_{tag}' if tag else ''}.png")

    # Integrating the piecewise hazard gives cumulative hazard H0(t); survival
    # for the centered covariate profile is exp(-H0(t)).
    cumulative_hazard_draws = np.concatenate(
        (
            np.zeros((baseline_draws.shape[0], 1)),
            np.cumsum(baseline_draws * INTERVAL_LENGTH, axis=1),
        ),
        axis=1,
    )
    cumulative_quantiles = np.quantile(
        cumulative_hazard_draws, [0.025, 0.5, 0.975], axis=0
    )
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(interval_edges, cumulative_quantiles[1], label="Posterior median")
    axis.fill_between(
        interval_edges,
        cumulative_quantiles[0],
        cumulative_quantiles[2],
        alpha=0.25,
        label="95% credible interval",
    )
    axis.set_xlabel("RFS time")
    axis.set_ylabel("Cumulative baseline hazard")
    axis.set_title("Cumulative baseline hazard")
    axis.legend()
    save_figure(figure, f"cumulative_baseline_hazard{f'_{tag}' if tag else ''}.png")

    survival_draws = np.exp(-cumulative_hazard_draws)
    survival_quantiles = np.quantile(survival_draws, [0.025, 0.5, 0.975], axis=0)

    # ---------------------------------------------\
    # Kaplan-Meier estimator: at each observed event time, multiply survival
    # by (1 - events / patients still at risk), handling tied events together.
    km_event_times = np.unique(times[events == 1])
    km_times = [0.0]
    km_survival = [1.0]
    survival_probability = 1.0
    for event_time in km_event_times:
        at_risk = np.count_nonzero(times >= event_time)
        events_at_time = np.count_nonzero((times == event_time) & (events == 1))
        survival_probability *= 1 - events_at_time / at_risk
        km_times.append(float(event_time))
        km_survival.append(survival_probability)
    if km_times[-1] < times.max():
        km_times.append(float(times.max()))
        km_survival.append(survival_probability)
    # ---------------------------------------------/

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(interval_edges, survival_quantiles[1], label="Posterior median")
    axis.fill_between(
        interval_edges,
        survival_quantiles[0],
        survival_quantiles[2],
        alpha=0.25,
        label="95% credible interval",
    )

    # ---------------------------------------------\
    axis.step(
        km_times,
        km_survival,
        where="post",
        linestyle="--",
        color="black",
        label="Kaplan-Meier (observed cohort)",
    )
    # ---------------------------------------------/

    axis.set_ylim(0, 1)
    axis.set_xlabel("RFS time")
    axis.set_ylabel("Survival probability")
    # axis.set_title("Survival probability over time")
    axis.set_title("Model baseline survival and cohort Kaplan-Meier estimate")
    axis.legend()
    save_figure(figure, f"baseline_survival{f'_{tag}' if tag else ''}.png")

    return tuple(saved_paths)


def comparison_plots(
    all_inference_data: az.InferenceData,
    stageI_inference_data: az.InferenceData,
    output_dir: str | Path | None = None
) -> tuple[Path, ...]:
    """Create and save posterior, hazard, survival, and fit-diagnostic plots."""
    plot_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).with_name("cox_ph_plots")
    )
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    def save_figure(fig: plt.Figure, filename: str) -> None:
        path = plot_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(path)

    all_posterior = all_inference_data.posterior
    all_predictor_cols = tuple(str(name) for name in all_posterior.coords["predictor"].values)
    all_interval_starts = all_posterior.coords["interval"].values.astype(float)
    all_n_predictors = len(all_predictor_cols)
    all_n_intervals = len(all_interval_starts)

    all_baseline_draws = (
        all_posterior["baseline_hazard"]
        .transpose("chain", "draw", "interval")
        .values.reshape(-1, all_n_intervals)
    )

    stageI_posterior = stageI_inference_data.posterior
    stageI_predictor_cols = tuple(str(name) for name in stageI_posterior.coords["predictor"].values)
    stageI_interval_starts = stageI_posterior.coords["interval"].values.astype(float)
    stageI_n_predictors = len(stageI_predictor_cols)
    stageI_n_intervals = len(stageI_interval_starts)

    stageI_baseline_draws = (
        stageI_posterior["baseline_hazard"]
        .transpose("chain", "draw", "interval")
        .values.reshape(-1, stageI_n_intervals)
    )

    # Exponentiated coefficients are hazard ratios; 1 is the no-effect value.
    all_hr_summary = summarize_hazard_ratios(all_inference_data, all_predictor_cols)
    figure, axis = plt.subplots(figsize=(10, max(5, 0.4 * all_n_predictors)))
    all_positions = np.arange(all_n_predictors)
    all_medians = all_hr_summary["median"].to_numpy()
    all_lower = all_hr_summary["95% CrI lower"].to_numpy()
    all_upper = all_hr_summary["95% CrI upper"].to_numpy()
    axis.errorbar(
        all_medians,
        all_positions,
        xerr=np.vstack((all_medians - all_lower, all_upper - all_medians)),
        fmt="o",
        capsize=3,
        label="All patients",
        alpha=0.7
    )
    stageI_hr_summary = summarize_hazard_ratios(stageI_inference_data, stageI_predictor_cols)
    stageI_positions = np.arange(stageI_n_predictors)
    stageI_medians = stageI_hr_summary["median"].to_numpy()
    stageI_lower = stageI_hr_summary["95% CrI lower"].to_numpy()
    stageI_upper = stageI_hr_summary["95% CrI upper"].to_numpy()
    axis.errorbar(
        stageI_medians,
        stageI_positions,
        xerr=np.vstack((stageI_medians - stageI_lower, stageI_upper - stageI_medians)),
        fmt="o",
        capsize=3,
        label="Stage I patients",
        alpha=0.7
    )
    axis.axvline(1, color="black", linestyle="--", linewidth=1)
    axis.set_xscale("log")
    axis.set_yticks(all_positions, all_predictor_cols)
    axis.invert_yaxis()
    axis.set_xlabel("Hazard ratio (log scale; points are posterior medians)")
    axis.set_title("Posterior hazard ratios with 95% credible intervals comparison")
    save_figure(figure, f"hazard_ratio_forest_comparison.png")

    all_interval_edges = np.append(
        all_interval_starts, all_interval_starts[-1] + INTERVAL_LENGTH
    )
    stageI_interval_edges = np.append(
        stageI_interval_starts, stageI_interval_starts[-1] + INTERVAL_LENGTH
    )

    all_cumulative_hazard_draws = np.concatenate(
        (
            np.zeros((all_baseline_draws.shape[0], 1)),
            np.cumsum(all_baseline_draws * INTERVAL_LENGTH, axis=1),
        ),
        axis=1,
    )
    all_cumulative_quantiles = np.quantile(
        all_cumulative_hazard_draws, [0.025, 0.5, 0.975], axis=0
    )
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(all_interval_edges, all_cumulative_quantiles[1], label="Posterior median")
    axis.fill_between(
        all_interval_edges,
        all_cumulative_quantiles[0],
        all_cumulative_quantiles[2],
        alpha=0.25,
        label="95% credible interval for all patients",
    )

    stageI_cumulative_hazard_draws = np.concatenate(
        (
            np.zeros((stageI_baseline_draws.shape[0], 1)),
            np.cumsum(stageI_baseline_draws * INTERVAL_LENGTH, axis=1),
        ),
        axis=1,
    )
    stageI_cumulative_quantiles = np.quantile(
        stageI_cumulative_hazard_draws, [0.025, 0.5, 0.975], axis=0
    )
    axis.plot(stageI_interval_edges, stageI_cumulative_quantiles[1], label="Posterior median")
    axis.fill_between(
        stageI_interval_edges,
        stageI_cumulative_quantiles[0],
        stageI_cumulative_quantiles[2],
        alpha=0.25,
        label="95% credible interval for stage I patients",
    )
    axis.set_xlabel("RFS time")
    axis.set_ylabel("Cumulative baseline hazard")
    axis.set_title("Cumulative baseline hazard comparison")
    axis.legend()
    save_figure(figure, f"cumulative_baseline_hazard_comparison.png")

    all_survival_draws = np.exp(-all_cumulative_hazard_draws)
    all_survival_quantiles = np.quantile(all_survival_draws, [0.025, 0.5, 0.975], axis=0)
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(all_interval_edges, all_survival_quantiles[1], label="Posterior median")
    axis.fill_between(
        all_interval_edges,
        all_survival_quantiles[0],
        all_survival_quantiles[2],
        alpha=0.25,
        label="95% credible interval for all patients",
    )

    stageI_survival_draws = np.exp(-stageI_cumulative_hazard_draws)
    stageI_survival_quantiles = np.quantile(stageI_survival_draws, [0.025, 0.5, 0.975], axis=0)
    axis.plot(stageI_interval_edges, stageI_survival_quantiles[1], label="Posterior median")
    axis.fill_between(
        stageI_interval_edges,
        stageI_survival_quantiles[0],
        stageI_survival_quantiles[2],
        alpha=0.25,
        label="95% credible interval for stage I patients",
    )

    axis.set_ylim(0, 1)
    axis.set_xlabel("RFS time")
    axis.set_ylabel("Survival probability")
    # axis.set_title("Survival probability over time")
    axis.set_title("Model baseline survival comparison")
    axis.legend()
    save_figure(figure, f"baseline_survival_comparison.png")

    return tuple(saved_paths)



if __name__ == "__main__":

    # all patients

    all_patient_data = pd.read_csv("./clinical_data_txnaive.csv")
    _, all_inference_data = fit_bayesian_cox_model(all_patient_data, ALL_PREDICTOR_COLS)

    all_predictor_cols = tuple(
        str(name) for name in all_inference_data.posterior.coords["predictor"].values
    )
    with open("cox_ph_summary.txt", "w") as summary_file:
        print("\nHazard ratios for all patients (relative to reference categories):", file=summary_file)
        print(
            summarize_hazard_ratios(all_inference_data, all_predictor_cols).round(3),
            file=summary_file,
        )
    print("\nPosterior summary for log hazard ratios:")
    print(az.summary(all_inference_data, var_names=["beta"], hdi_prob=0.95))
    print("\nHazard ratios (relative to reference categories):")
    print(summarize_hazard_ratios(all_inference_data, all_predictor_cols).round(3))

    plot_paths = summary_plots(all_patient_data, ALL_PREDICTOR_COLS, all_inference_data, tag="all")
    print(f"\nSaved {len(plot_paths)} diagnostic plots to {plot_paths[0].parent}:")
    for path in plot_paths:
        print(f"  {path.name}")

    # stage I patients

    stageI_patient_data = pd.read_csv("./clinical_data_txnaive_stageI.csv")
    _, stageI_inference_data = fit_bayesian_cox_model(stageI_patient_data, STAGEI_PREDICTOR_COLS)

    stageI_predictor_cols = tuple(
        str(name) for name in stageI_inference_data.posterior.coords["predictor"].values
    )
    with open("cox_ph_summary.txt", "a") as summary_file:
        print("\n\n\nHazard ratios for stage I patients (relative to reference categories):", file=summary_file)
        print(
            summarize_hazard_ratios(stageI_inference_data, stageI_predictor_cols).round(3),
            file=summary_file,
        )
    print("\nPosterior summary for log hazard ratios:")
    print(az.summary(stageI_inference_data, var_names=["beta"], hdi_prob=0.95))
    print("\nHazard ratios (relative to reference categories):")
    print(summarize_hazard_ratios(stageI_inference_data, stageI_predictor_cols).round(3))

    plot_paths = summary_plots(stageI_patient_data, STAGEI_PREDICTOR_COLS, stageI_inference_data, tag="stageI_patients")
    print(f"\nSaved {len(plot_paths)} diagnostic plots to {plot_paths[0].parent}:")
    for path in plot_paths:
        print(f"  {path.name}")

    # comparison plots

    plot_paths = comparison_plots(all_inference_data, stageI_inference_data)
    print(f"\nSaved {len(plot_paths)} diagnostic plots to {plot_paths[0].parent}:")
    for path in plot_paths:
        print(f"  {path.name}")