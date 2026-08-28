"""Stage 3c — OLS association between a KPI and its candidate external drivers.

This is the only Stage 3 method that fits a model rather than doing exact arithmetic, so it
is also the only one that can be wrong in an interesting way. Six decisions are what keep it
defensible.

**Association, never causation.** Every coefficient leaves this module carrying
`"association, not proven causal"`. `ARCHITECTURE_SPEC.md` §5c is explicit about it, and the
combiner only escalates the language when an independent method agrees.

**No lookahead — the same rule as Stage 2.** The model is refitted per request on the
trailing `analysis.regression.training_days` ending at `as_of`. Fitting once over the whole
730-day panel and reading off a past date would leak the future into the past, and every
backtest would look excellent for the wrong reason.

**Regress on the signal, not on a constant.** `contracts/kpi_contracts.yaml` records that
72.6% of marketing rows sit at exactly 50.0, which is a "no active campaign" floor rather
than a measurement. The driver declares `regression_transform: excess_over_baseline`, so the
feature is `campaign_spend_excess`; raw spend would spend three-quarters of the sample on a
constant and shrink the coefficient toward zero.

**A driver derived from the KPI is not a driver of it.** Regressing GOV on AOV would recover
an identity, not an association, so candidates come from the contract: only drivers the KPI's
`known_drivers` list names *and* whose `method` is `ols_regression`. Price and volume are
routed to PVM, where they belong, and `evidence_only` drivers (competitor activity, which has
no data at all) are excluded by the contract's own hard rule.

**A lagged KPI control, so coefficients are partial of the trend.** Without it, anything that
drifts with the KPI collects credit for the drift. With it, each coefficient is the
association net of where the series already was a week ago. The lag is a control and is never
reported as a driver.

**Contributions, not just coefficients.** A coefficient in "rupees of GOV per rupee of excess
spend" cannot be compared against one in "rupees per delivery minute". So each driver's
implied contribution is `beta x (driver's own window change)`, in the KPI's units — directly
comparable to the PVM and drill-down components, and summable into an "the model accounts for
X% of the observed movement" diagnostic that is reported whether it is flattering or not.

Run:  py -3 -m src.analytics.drivers_regression 2026-11-01 cancellation_rate --region North
      py -3 -m src.analytics.drivers_regression 2025-10-20 orders_count
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analytics.windows import WindowPair, window_pair
from src.contracts import KpiContract, load_contract
from src.ingestion.build_gold import grain_label, read_gold

CAUSATION_NOTE = "association, not proven causal"
LAG_FEATURE = "kpi_lag"


@dataclass(frozen=True)
class FeatureSpec:
    """How a registry driver becomes one column of the design matrix.

    `build` receives the monitor-grain daily frame and returns a single series. Anything not
    listed here is reported as unevaluated with a reason, rather than silently missing.
    """

    driver: str
    column: str
    label: str
    build: object
    unit: str


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0, np.nan)


# Driver -> feature. Every expression is a column of `kpi_monitor`, so the feature table needs
# no joins: Phase 2 already conformed marketing spend and the calendar onto the monitor grains.
FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        "marketing_spend",
        "campaign_spend_excess",
        "Campaign spend above the 50.0 no-campaign floor",
        lambda f: f.campaign_spend_excess,
        "currency/day",
    ),
    FeatureSpec(
        "festival_calendar",
        "is_festival",
        "Festival day flag",
        lambda f: f.is_festival.astype(float),
        "0/1",
    ),
    FeatureSpec(
        "delivery_performance",
        "delivery_overrun_minutes",
        "Actual minus estimated delivery minutes",
        lambda f: f.delivery_overrun_minutes,
        "minutes",
    ),
    FeatureSpec(
        "delivery_partner_availability",
        "distinct_delivery_partners",
        "Distinct delivery partners active (proxy)",
        lambda f: f.distinct_delivery_partners.astype(float),
        "partners/day",
    ),
    FeatureSpec(
        "restaurant_capacity",
        "orders_per_restaurant",
        "Orders per active restaurant (proxy)",
        lambda f: _ratio(f.total_orders, f.distinct_restaurants),
        "orders/restaurant",
    ),
    FeatureSpec(
        "cancellation_rate",
        "cancellation_rate",
        "Share of orders cancelled",
        lambda f: f.cancellation_rate,
        "rate",
    ),
    FeatureSpec(
        "discounting",
        "discount_share",
        "Discount as a share of gross order value",
        lambda f: _ratio(f.discount_amount, f.total_order_value),
        "share",
    ),
)

FEATURES_BY_DRIVER = {spec.driver: spec for spec in FEATURE_SPECS}


@dataclass
class DriverAssociation:
    """One coefficient, with everything needed to judge whether to believe it."""

    driver: str
    feature: str
    label: str
    unit: str
    coefficient: float
    beta_standardized: float | None
    std_error: float
    t_statistic: float
    p_value: float
    significant: bool
    driver_change: float | None
    contribution: float | None
    note: str = CAUSATION_NOTE
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "driver": self.driver,
            "feature": self.feature,
            "label": self.label,
            "unit": self.unit,
            "coefficient": self.coefficient,
            "beta_standardized": self.beta_standardized,
            "std_error": self.std_error,
            "t_statistic": self.t_statistic,
            "p_value": self.p_value,
            "significant": self.significant,
            "driver_window_change": self.driver_change,
            "contribution": self.contribution,
            "note": self.note,
            "flags": list(self.flags),
        }


@dataclass
class RegressionResult:
    kpi: str
    pair: WindowPair
    dimensions: dict[str, str]
    grain: str
    observations: int = 0
    training_start: str | None = None
    training_end: str | None = None
    r_squared: float | None = None
    adj_r_squared: float | None = None
    associations: list[DriverAssociation] = field(default_factory=list)
    lag_coefficient: float | None = None
    total_change: float | None = None
    explained_change: float | None = None
    explained_share: float | None = None
    max_feature_correlation: float | None = None
    collinear_pairs: list[tuple[str, str, float]] = field(default_factory=list)
    not_evaluated: dict[str, str] = field(default_factory=dict)
    status: str = "ok"
    flags: list[str] = field(default_factory=list)

    def ranked(self) -> list[DriverAssociation]:
        """Strongest implied contribution first; unquantifiable ones fall to the bottom."""
        return sorted(
            self.associations, key=lambda a: abs(a.contribution or 0.0), reverse=True
        )

    def as_dict(self) -> dict:
        return {
            "kpi": self.kpi,
            "method": "ols_regression",
            "window": self.pair.as_dict(),
            "dimensions": dict(self.dimensions),
            "grain": self.grain,
            "training": {
                "observations": self.observations,
                "start": self.training_start,
                "end": self.training_end,
                "r_squared": self.r_squared,
                "adj_r_squared": self.adj_r_squared,
                "lag_coefficient": self.lag_coefficient,
            },
            "associations": [a.as_dict() for a in self.ranked()],
            "total_change": self.total_change,
            "explained_change": self.explained_change,
            "explained_share": self.explained_share,
            "max_feature_correlation": self.max_feature_correlation,
            "collinear_pairs": [list(p) for p in self.collinear_pairs],
            "not_evaluated": dict(self.not_evaluated),
            "status": self.status,
            "flags": list(self.flags),
            "caveat": CAUSATION_NOTE,
        }


def candidate_drivers(kpi_id: str, contract: KpiContract | None = None) -> list[str]:
    """The KPI's own declared drivers that this method is allowed to test.

    Contract-driven on purpose: it is what stops GOV being regressed on AOV (an identity,
    routed to PVM) and stops `competitor_activity` — declared `evidence_only`, with no data
    anywhere in this dataset — from ever receiving a number.
    """
    contract = contract or load_contract()
    kpi = contract.kpi(kpi_id)
    selected = []
    for driver_id in kpi.known_drivers:
        driver = contract.driver(driver_id)
        if driver.evidence_only or driver.method != "ols_regression":
            continue
        if driver_id == kpi_id:
            continue  # a KPI cannot be a driver of itself
        selected.append(driver_id)
    return selected


def monitor_series(
    kpi_id: str, dimensions: dict[str, str] | None = None, monitor: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The one monitor-grain cell's daily history — the same rows Stage 2 measured."""
    dimensions = dict(dimensions or {})
    frame = read_gold("kpi_monitor") if monitor is None else monitor
    grain = grain_label(list(dimensions))
    frame = frame[frame.grain == grain]
    for dimension, level in dimensions.items():
        frame = frame[frame[dimension].astype(str) == str(level)]
    return frame.sort_values("date").reset_index(drop=True)


def build_feature_table(
    kpi_id: str,
    as_of: pd.Timestamp,
    dimensions: dict[str, str] | None = None,
    contract: KpiContract | None = None,
    monitor: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, FeatureSpec], dict[str, str]]:
    """Daily design matrix over the trailing training window, up to and including `as_of`."""
    contract = contract or load_contract()
    config = contract.analysis.regression
    history = monitor_series(kpi_id, dimensions, monitor=monitor)
    history = history[history.date <= as_of]

    table = pd.DataFrame({"date": history.date.to_numpy(), "y": history[kpi_id].to_numpy()})
    used: dict[str, FeatureSpec] = {}
    skipped: dict[str, str] = {}

    for driver_id in candidate_drivers(kpi_id, contract):
        spec = FEATURES_BY_DRIVER.get(driver_id)
        if spec is None:
            skipped[driver_id] = (
                "no measurable column exists for this driver in the gold marts"
            )
            continue
        try:
            table[spec.column] = np.asarray(spec.build(history), dtype="float64")
        except (AttributeError, KeyError) as error:
            skipped[driver_id] = f"feature could not be built: {error}"
            continue
        used[driver_id] = spec

    if config.include_lagged_kpi:
        table[LAG_FEATURE] = table.y.shift(config.lag_days)

    # Trailing window only. The lag column needs `lag_days` rows before the window starts, so
    # it is computed on the full history first and sliced afterwards — never the reverse.
    window_start = as_of - pd.Timedelta(days=config.training_days - 1)
    table = table[(table.date >= window_start) & (table.date <= as_of)]
    return table.reset_index(drop=True), used, skipped


def _window_change(series: pd.Series, dates: pd.Series, pair: WindowPair) -> float | None:
    current = series[(dates >= pair.current_start) & (dates <= pair.current_end)].dropna()
    prior = series[(dates >= pair.prior_start) & (dates <= pair.prior_end)].dropna()
    if current.empty or prior.empty:
        return None
    return float(current.mean() - prior.mean())


def fit(
    as_of_date,
    kpi_id: str,
    dimensions: dict[str, str] | None = None,
    contract: KpiContract | None = None,
    monitor: pd.DataFrame | None = None,
    pair: WindowPair | None = None,
) -> RegressionResult:
    """Fit the trailing OLS and translate its coefficients into KPI-unit contributions."""
    contract = contract or load_contract()
    config = contract.analysis.regression
    dimensions = dict(dimensions or {})
    pair = pair or window_pair(as_of_date, contract=contract)

    result = RegressionResult(
        kpi=kpi_id,
        pair=pair,
        dimensions=dimensions,
        grain=grain_label(list(dimensions)),
    )
    table, used, skipped = build_feature_table(
        kpi_id, pair.as_of, dimensions, contract=contract, monitor=monitor
    )
    result.not_evaluated = dict(skipped)

    feature_columns = [spec.column for spec in used.values()]
    if config.include_lagged_kpi:
        feature_columns.append(LAG_FEATURE)

    if not feature_columns:
        result.status = "no_features"
        result.flags.append(
            "no candidate driver of this KPI has a measurable column in the gold marts"
        )
        return result

    # Drop constant columns before fitting: a feature that never varies in the training
    # window carries no information and would make the design matrix singular.
    usable = table.dropna(subset=["y", *feature_columns])
    for driver_id, spec in list(used.items()):
        if usable.empty or float(usable[spec.column].std(ddof=0)) < config.min_feature_variation:
            result.not_evaluated[driver_id] = (
                f"no variation in the {config.training_days}-day training window "
                f"(constant at {0.0 if usable.empty else float(usable[spec.column].iloc[0]):.4g})"
            )
            used.pop(driver_id)
            feature_columns.remove(spec.column)

    if len(usable) < config.min_observations:
        result.status = "insufficient_history"
        result.observations = int(len(usable))
        result.flags.append(
            f"only {len(usable)} usable days in the trailing {config.training_days}-day "
            f"window, below the {config.min_observations} the contract requires — no "
            f"regression was fitted"
        )
        return result
    if not used:
        result.status = "no_varying_features"
        result.observations = int(len(usable))
        result.flags.append(
            "every candidate driver was constant across the training window"
        )
        return result

    exog = sm.add_constant(usable[feature_columns].astype("float64"), has_constant="add")
    model = sm.OLS(usable.y.astype("float64"), exog).fit()

    result.observations = int(len(usable))
    result.training_start = str(usable.date.min().date())
    result.training_end = str(usable.date.max().date())
    result.r_squared = float(model.rsquared)
    result.adj_r_squared = float(model.rsquared_adj)
    if LAG_FEATURE in model.params.index:
        result.lag_coefficient = float(model.params[LAG_FEATURE])

    y_std = float(usable.y.std(ddof=0))
    for driver_id, spec in used.items():
        coefficient = float(model.params[spec.column])
        feature_std = float(usable[spec.column].std(ddof=0))
        beta = (
            coefficient * feature_std / y_std
            if config.standardize and y_std > 0
            else None
        )
        driver_change = _window_change(table[spec.column], table.date, pair)
        contribution = None if driver_change is None else coefficient * driver_change
        p_value = float(model.pvalues[spec.column])
        association = DriverAssociation(
            driver=driver_id,
            feature=spec.column,
            label=spec.label,
            unit=spec.unit,
            coefficient=coefficient,
            beta_standardized=beta,
            std_error=float(model.bse[spec.column]),
            t_statistic=float(model.tvalues[spec.column]),
            p_value=p_value,
            significant=p_value <= config.max_p_value_to_report,
            driver_change=driver_change,
            contribution=contribution,
        )
        if not association.significant:
            association.flags.append(
                f"p={p_value:.3f} is above the contract's {config.max_p_value_to_report} "
                f"reporting threshold - reported but marked not significant"
            )
        if driver_change is None:
            association.flags.append(
                "the driver has no observed value in one of the comparison windows, so no "
                "contribution can be implied from its coefficient"
            )
        result.associations.append(association)

    # Collinearity: two features moving together make their individual coefficients
    # unstable, so the diagnostic travels with the result instead of being assumed away.
    if len(feature_columns) > 1:
        correlations = usable[feature_columns].corr().abs()
        np.fill_diagonal(correlations.values, np.nan)
        result.max_feature_correlation = float(np.nanmax(correlations.values))
        for i, left in enumerate(feature_columns):
            for right in feature_columns[i + 1 :]:
                value = float(correlations.loc[left, right])
                if value >= config.collinearity_warn_correlation:
                    result.collinear_pairs.append((left, right, value))
        if result.collinear_pairs:
            result.flags.append(
                f"{len(result.collinear_pairs)} feature pair(s) correlate at or above "
                f"{config.collinearity_warn_correlation:.2f}; the individual coefficients "
                f"in those pairs cannot be read separately"
            )

    result.total_change = _window_change(table.y, table.date, pair)
    quantified = [a.contribution for a in result.associations if a.contribution is not None]
    result.explained_change = float(sum(quantified)) if quantified else None
    if result.total_change not in (None, 0) and result.explained_change is not None:
        result.explained_share = result.explained_change / result.total_change
    return result


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OLS driver associations for a KPI movement")
    parser.add_argument("as_of_date")
    parser.add_argument("kpi")
    parser.add_argument("--region")
    parser.add_argument("--channel")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    dimensions = {k: v for k, v in (("region", args.region), ("channel", args.channel)) if v}
    result = fit(args.as_of_date, args.kpi, dimensions)

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
        return 0

    cell = ", ".join(f"{k}={v}" for k, v in dimensions.items()) or "total"
    print(f"\n{args.kpi} @ {cell}  {result.pair.label()}")
    if result.status != "ok":
        print(f"  status: {result.status}")
    else:
        print(
            f"  fitted on {result.observations} days "
            f"({result.training_start} .. {result.training_end})  "
            f"R2 {result.r_squared:.3f}  adj {result.adj_r_squared:.3f}"
        )
        print(f"  {'driver':<32}{'coef':>12}{'beta':>8}{'p':>8}{'d driver':>12}{'contrib':>14}")
        for association in result.ranked():
            beta = "n/a" if association.beta_standardized is None else f"{association.beta_standardized:+.2f}"
            change = "n/a" if association.driver_change is None else f"{association.driver_change:+.3f}"
            contribution = (
                "n/a" if association.contribution is None else f"{association.contribution:+,.4f}"
            )
            star = " " if association.significant else "."
            print(
                f"  {star}{association.driver:<31}{association.coefficient:>+12.4g}"
                f"{beta:>8}{association.p_value:>8.3f}{change:>12}{contribution:>14}"
            )
        if result.total_change is not None:
            share = "n/a" if result.explained_share is None else f"{result.explained_share:+.0%}"
            print(
                f"\n  observed change {result.total_change:+,.4f}; the model's drivers account "
                f"for {share} of it"
            )
        if result.max_feature_correlation is not None:
            print(f"  max feature correlation {result.max_feature_correlation:.2f}")
        for left, right, value in result.collinear_pairs:
            print(f"  ~ {left} and {right} correlate at {value:.2f}")
    for driver_id, reason in result.not_evaluated.items():
        print(f"  - {driver_id}: not evaluated ({reason})")
    for flag in result.flags:
        print(f"  ! {flag}")
    print(f"\n  {CAUSATION_NOTE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
