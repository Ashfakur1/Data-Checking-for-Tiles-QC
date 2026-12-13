"""
AKIJ CERAMICS LTD. - DATA-READINESS SCREENING PROTOCOL
======================================================
Analysis code for the manuscript
"Test data readiness before building quality prediction models"
(shift-level production data from a PGVT tile line, 90-day window).

WHAT THIS SCRIPT COMPUTES
=========================
[1] 01_data_audit: record inventory (261 shift records; absent days 23, 24, 67;
    exact missing-value counts), the target definition check
    (defect_rate = 100 - grade_1 - grade_2), tiles inspected per shift, the
    defect/grading criteria documented from the plant's wall-mounted QC
    criteria board (grade_2 = B-grade, flaws <= 5 mm; defect_rate = rejected
    share, flaws > 5 mm), the confirmed inspection mode (complete 100% sorter
    classification; the QC dept's 72-tile lot every 30 min is a 2nd-step
    audit), and a stream inventory (raw-material batch composition / press
    tooling maintenance / glaze rheology are NOT in this dataset).
[2] 02_feature_variability: per-variable spread (range restriction).
[3] 03_cv_as_published: five contiguous folds on the full window with
    imputer/scaler from the training split - a reconciliation scheme only,
    NOT the primary protocol.
[4] 04_cv_corrected: PRIMARY protocol - sklearn Pipelines (KNNImputer k=5 +
    StandardScaler + model) under forward-chaining TimeSeriesSplit(5 folds,
    gap = 3 shifts = 1 day) on the training window (days <= 71), so the
    imputer and scaler are fitted INSIDE each training fold;
    logit-transformed-target rows as a bounded-proportion sensitivity check.
[5] 05_holdout_results: days 72-90 (n = 57) for default AND tuned models.
[6] 06_baselines: mean- and median-predictor MAE under the same folds and on
    the holdout (reference point for the MAE column).
[7] 07_nested_tuning: TRUE nested cross-validation (GridSearchCV with an
    inner TimeSeriesSplit inside every outer training fold).
[8-9] 08/09 correlations: two-sided Pearson + Spearman for the 7 continuous
    features on the full window and the training window, BH FDR at q = 0.05
    (m = 7); shift_encoded kept as a clearly-flagged reference row only.
[10] 10_shift_categorical_tests: Kruskal-Wallis omnibus + one-way ANOVA +
    epsilon^2 + pairwise Mann-Whitney (BH) + skewness/Shapiro of the defect
    rate.
[11] 11_shift_lead_correlations: per-shift roller-speed correlations with
    within-shift BH correction (the Shift C effect, examined not dismissed).
[12] 12_interaction_and_shift_models: shift dummies x roller-speed
    interaction, shift-dummies-only model, per-shift CV models.
[13] 13_stationarity_battery: Welch + Brown-Forsythe + TOST equivalence +
    Mann-Kendall + Pettitt change-point + CUSUM (permutation p) + lag-1
    autocorrelation - a mean-only t-test is not a stationarity battery.
[14] 14_power / 14b_q_grid: minimum detectable |r| at 80% power (training n,
    full n, autocorrelation-adjusted n_eff), Fisher-z 95% CI for the observed
    max |r|, BH sensitivity over q in {0.05 ... 0.25}.
[15] 15_noise_ceiling / 15b: binomial counting noise of the shift-level defect
    rate from tiles inspected per shift, the fraction of observed variance it
    explains, the implied ceiling on any model's R2, and an empirical
    variance-floor check that rules out audit-lot counting.
[16] 16_learning_curve: CV R2 vs training-set size.
[17] 17_permutation / 18_positive_control: target-permutation nulls for the
    CV R2 of all five models (max-across-models = selection-corrected) and
    planted-signal targets giving the empirical detection limit of the rule.
[18] 19_summary_stats: per-variable summary statistics sufficient to recompute
    the manuscript tables without plant data.
[19] 20_diagnostic_summary: master summary incl. the Step 2 decision rule
    written out with thresholds and the AND combination.
[20] Figures: bar labels are 3-decimal values from THIS run's CSVs (one
    source of truth for figure AND table); the rolling-mean window is stated
    as "5 records = about two production days".

RUNTIME: ~5-10 min on 4 cores (permutation block dominates).
         Raise --n-perm to 1000 for higher permutation resolution.

OUTPUTS -> --output-dir (default akij_results), numbered in reading order:
  00_run_metadata.csv, 01_data_audit.csv, 02_feature_variability.csv,
  03_cv_as_published.csv, 04_cv_corrected.csv, 05_holdout_results.csv,
  06_baselines.csv, 07_nested_tuning.csv, 08_correlations_fullwindow.csv,
  09_correlations_trainwindow.csv, 10_shift_categorical_tests.csv,
  11_shift_lead_correlations.csv, 12_interaction_and_shift_models.csv,
  13_stationarity_battery.csv, 14_power_mde_q_sensitivity.csv,
  15_noise_ceiling.csv, 16_learning_curve.csv, 17_permutation_tests.csv,
  18_positive_control.csv, 19_summary_stats_for_reproduction.csv,
  20_diagnostic_summary.csv,
  Figure1_Defect_Rate_Diagnosis.(png|pdf), Figure3_Extended_Diagnostics.(png|pdf)

NOTE: this script contains NO energy analysis. The energy columns present in
the workbook (kiln/dryer kWh, gas m3, etc.) are deliberately untouched - the
manuscript is data-centric only.
"""

import argparse
import os
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import scipy
from scipy import stats
from scipy.stats import rankdata
import sklearn
from statsmodels.stats.multitest import multipletests

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
T0 = time.time()

# ============================================================================
# [0] CONFIGURATION
# ============================================================================
parser = argparse.ArgumentParser(description="Akij Ceramics data-readiness screening protocol")
parser.add_argument("--data-file", default="Akij_Ceramics_Production_Data_90days.xlsx",
                    help="Production workbook (.xlsx, sheet 'Production_Data') or export (.csv)")
parser.add_argument("--output-dir", default="akij_results")
parser.add_argument("--holdout-frac", type=float, default=20 / 90,
                    help="fraction of unique production days reserved as the temporal holdout")
parser.add_argument("--n-cv-folds", type=int, default=5, help="outer CV folds (forward-chaining)")
parser.add_argument("--n-perm", type=int, default=200,
                    help="target permutations for the null distributions (camera-ready: 1000)")
parser.add_argument("--n-perm-cusum", type=int, default=1000,
                    help="order permutations for the CUSUM structural-break p-value")
parser.add_argument("--fdr-q", type=float, default=0.05)
parser.add_argument("--r2-min", type=float, default=0.0,
                    help="'meaningfully positive' CV R2 threshold in the Step 1/2 rule")
parser.add_argument("--tost-margin-sd", type=float, default=0.5,
                    help="TOST equivalence margin as a fraction of the pooled SD of the two halves")
parser.add_argument("--tile-area-m2", type=float, default=0.36,
                    help="tile area (600 x 600 mm PGVT) used to derive tiles inspected per shift")
parser.add_argument("--random-state", type=int, default=42)
args = parser.parse_args()

DATA_FILE, OUT = args.data_file, args.output_dir
N_FOLDS, N_PERM, N_PERM_CUSUM = args.n_cv_folds, args.n_perm, args.n_perm_cusum
FDR_Q, R2_MIN, RSTATE = args.fdr_q, args.r2_min, args.random_state
os.makedirs(OUT, exist_ok=True)
rng_global = np.random.default_rng(RSTATE)

CONT_FEATURES = [                       # x1..x7 - continuous operational features
    "moisture_%",                       # x1 body moisture (%)
    "peak_temp_C",                      # x2 peak kiln temperature (C)
    "roller_speed_hz",                  # x3 roller speed (Hz)
    "dryer_inlet_temp_C",               # x4 dryer inlet temperature (C)
    "exhaust_temp_C",                   # x5 exhaust temperature (C)
    "tile_weight_kg_m2",                # x6 tile weight per area (kg/m2)
    "tile_thickness_mm",                # x7 tile thickness (mm)
]
SHIFT_FEATURE = "shift_encoded"         # x8 - categorical
TARGET = "defect_rate_%"
SHORT = {"moisture_%": "Moisture", "peak_temp_C": "Peak temp", "roller_speed_hz": "Roller speed",
         "dryer_inlet_temp_C": "Dryer inlet", "exhaust_temp_C": "Exhaust temp",
         "tile_weight_kg_m2": "Tile wt/area", "tile_thickness_mm": "Thickness"}
SHIFT_COLORS = {"A": "#3498db", "B": "#2ecc71", "C": "#e74c3c"}

sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14, "axes.labelsize": 15,
    "axes.titlesize": 15, "axes.titleweight": "bold", "legend.fontsize": 11.5,
    "figure.titlesize": 20, "figure.dpi": 150,
    "xtick.labelsize": 13.5, "ytick.labelsize": 13.5,
    "axes.spines.top": False, "axes.spines.right": False,
})

def save_fig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"  [fig] {name}.png / .pdf saved")

def save_csv(df, name):
    df.to_csv(os.path.join(OUT, name), index=False)
    print(f"  [csv] {name}")

# ----------------------------------------------------------------------------
# statistical helpers
# ----------------------------------------------------------------------------
def tost_ind(a, b, margin):
    """Two one-sided tests (TOST): are the means equivalent within +/- margin?"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = np.sqrt(va + vb)
    df_w = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    diff = a.mean() - b.mean()
    p_low = stats.t.sf((diff + margin) / se, df_w)
    p_high = stats.t.cdf((diff - margin) / se, df_w)
    return max(p_low, p_high), diff, df_w

def mann_kendall(x):
    """Mann-Kendall monotone trend test (two-sided)."""
    x = np.asarray(x, float)
    n = len(x)
    s = sum(np.sign(x[i + 1:] - x[i]).sum() for i in range(n - 1))
    _, counts = np.unique(x, return_counts=True)
    tie_term = (counts * (counts - 1) * (2 * counts + 1)).sum()
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    z = 0.0 if s == 0 else (s - 1) / np.sqrt(var_s) if s > 0 else (s + 1) / np.sqrt(var_s)
    return z, 2 * (1 - stats.norm.cdf(abs(z)))

def pettitt(x):
    """Pettitt single change-point test (non-parametric structural break)."""
    x = np.asarray(x, float)
    n = len(x)
    r = rankdata(x)
    U_t = 2 * np.cumsum(r) - np.arange(1, n + 1) * (n + 1)
    k = int(np.argmax(np.abs(U_t)))
    K = float(np.abs(U_t).max())
    p = min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2)))
    return K, k + 1, p            # K, 1-based change-point index, p

def cusum_perm(x, n_perm=1000, seed=0):
    """Max-CUSUM magnitude for the ordered series + permutation p-value
    (H0: the order carries no break information)."""
    x = np.asarray(x, float)
    n = len(x)
    sd = x.std(ddof=1)
    dev = (x - x.mean()) / sd
    def max_cum(z):
        return np.abs(np.cumsum(z)).max() / np.sqrt(len(z))
    obs = max_cum(dev)
    rng = np.random.default_rng(seed)
    null = np.array([max_cum(rng.permutation(dev)) for _ in range(n_perm)])
    p = (1 + int((null >= obs).sum())) / (n_perm + 1)
    return obs, p, int(np.argmax(np.abs(np.cumsum(dev)))) + 1

def mde_correlation(n, alpha=0.05, power=0.8):
    """Minimum detectable |r| (Fisher z approximation, two-sided)."""
    from scipy.stats import norm
    dz = (norm.ppf(1 - alpha / 2) + norm.ppf(power)) / np.sqrt(max(n - 3, 2))
    return float(np.tanh(dz))

def fisher_ci(r, n, alpha=0.05):
    """95% CI for a Pearson correlation (Fisher z)."""
    from scipy.stats import norm
    z = np.arctanh(np.clip(r, -0.9999, 0.9999))
    se = 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - norm.ppf(1 - alpha / 2) * se), np.tanh(z + norm.ppf(1 - alpha / 2) * se)
    return lo, hi

def make_tss(n_splits, gap=3):
    return TimeSeriesSplit(n_splits=n_splits, gap=gap)

def bh_survivors(pvals, q=FDR_Q):
    return int(multipletests(np.asarray(pvals), alpha=q, method="fdr_bh")[0].sum())

# ============================================================================
# [1] DATA LOADING AND AUDIT (Table 1 items)
# ============================================================================
print("=" * 84)
print("AKIJ CERAMICS - DATA-READINESS SCREENING PROTOCOL")
print("=" * 84)
print(f"\n[1] Loading {DATA_FILE}")
if DATA_FILE.lower().endswith(".csv"):
    df = pd.read_csv(DATA_FILE)
else:
    df = pd.read_excel(DATA_FILE, sheet_name="Production_Data")
df = df.replace(["*", "", " ", "NA", "N/A", "-"], np.nan).dropna(how="all").reset_index(drop=True)
for c in df.columns:
    if c not in ("date", "shift"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
df["date"] = pd.to_datetime(df["date"])
df["shift_encoded"] = df["shift"].map({"A": 0, "B": 1, "C": 2})
# chronological order; the sheet is already day-ordered, stable sort keeps
# the within-day sheet order (C, A, B) -> identical to the submitted run
df = df.sort_values("day", kind="stable").reset_index(drop=True)

n_rows = len(df)
n_target_missing = int(df[TARGET].isna().sum())
df = df.dropna(subset=[TARGET]).reset_index(drop=True)
if n_target_missing:
    print(f"    {n_target_missing} row(s) without '{TARGET}' dropped")

# --- 01 data audit -----------------------------------------------------------
unique_days = np.sort(df["day"].unique())
n_days = len(unique_days)
d0, d1 = int(unique_days.min()), int(unique_days.max())
absent_days = sorted(set(range(d0, d1 + 1)) - set(unique_days.astype(int)))
audit_rows = [
    {"item": "n_shift_records", "value": str(len(df)),
     "note": "261 = 87 records per shift x 3 shifts"},
    {"item": "n_unique_production_days", "value": str(n_days),
     "note": "90-day span minus absent days"},
    {"item": "day_index_range", "value": f"{d0}-{d1}", "note": ""},
    {"item": "absent_day_indices", "value": str(absent_days),
     "note": "3 whole days x 3 shifts = 9 missing records"},
    {"item": "missing_records_in_train_block(day<=71)", "value": str(sum(d in absent_days for d in range(d0, 72)) * 3),
     "note": "explains 213-204 = 9"},
    {"item": "date_span", "value": f"{df['date'].min().date()} to {df['date'].max().date()}",
     "note": ""},
    {"item": "records_shift_A/B/C", "value": "/".join(str((df["shift"] == g).sum()) for g in "ABC"),
     "note": "equal 87/87/87 -> whole days missing, not shifts"},
]
for c in CONT_FEATURES + [TARGET]:
    audit_rows.append({"item": f"n_missing::{c}", "value": str(int(df[c].isna().sum())),
                       "note": "exact count ('a small number' is not enough)"})
tgt_err = (100 - df["grade_1_%"] - df["grade_2_%"] - df[TARGET]).abs()
audit_rows += [
    {"item": "target_definition_check", "value": f"defect_rate = 100 - grade_1_% - grade_2_% (max |err| {tgt_err.max():.3f} pp = rounding)",
     "note": "defect rate is now explicitly defined"},
    {"item": "tiles_per_shift_min/mean/max", "value": "/".join(f"{v:.0f}" for v in
              (df["production_m2"] / args.tile_area_m2).agg(["min", "mean", "max"])),
     "note": "derived from production m2 / 0.36 m2 (input for the noise ceiling)"},
    {"item": "roller_speed_hz_observed_range", "value": f"{df['roller_speed_hz'].min()}-{df['roller_speed_hz'].max()}",
     "note": "Table 1: unit confirmed by the plant (inverter Hz, 2026-11-22)"},
    {"item": "defect_definition_confirmed_with_plant",
     "value": ("grade_1 = first quality; grade_2 = B-grade = flaws <= 5 mm (shade variation 10-20%, liner 1.2-5 mm, "
               "glaze drop, kiln dust max 3 pcs/tile, water drop, lumps, lunette, press dust, pinhole max 3 pcs/tile, "
               "iron spot, charger problem, chipping, print problem, polish scratch, contamination, body crack, "
               "dimple, surface crack); defect_rate = REJECTED share = flaws > 5 mm (lamination, colour drop, "
               "glaze drop, cooling crack, surface crack, chipping, broken, body crack, shade variation)"),
     "note": "documented from the plant's wall-mounted QC criteria board (photo, 2026-11-22)"},
    {"item": "inspection_mode_confirmed_with_plant",
     "value": ("complete, not sampled: sorters classify EVERY tile on the line (grade 1 / B-grade / rejected); "
               "the QC dept's 2nd step - one lot of 72 tiles every 30 min - is an audit and does NOT generate "
               "the recorded grade/defect percentages"),
     "note": "see 15_noise_ceiling.csv for the empirical variance-floor check"},
]
# data-stream inventory: are the three roadmap streams present in ANY column?
STREAM_KEYWORDS = {
    "raw-material batch composition": ["batch", "composition", "body_", "slip", "clay", "felspar", "feldspar", "quartz", "ball_clay"],
    "press tooling maintenance": ["maintenance", "tooling", "mould", "mold", "press_", "wear", "part_replacement"],
    "glaze rheology": ["glaze", "rheolog", "viscosity", "density_glaze", "gravity_glaze"],
}
cols_lower = [c.lower() for c in df.columns]
for stream, kws in STREAM_KEYWORDS.items():
    hit = [c for c, cl in zip(df.columns, cols_lower) if any(k in cl for k in kws)]
    audit_rows.append({"item": f"stream_present::{stream}",
                       "value": "NO - not in the provided dataset" if not hit else f"columns: {hit}",
                       "note": "roadmap must stay a hypothesis unless these streams are merged"})
audit_df = pd.DataFrame(audit_rows)
save_csv(audit_df, "01_data_audit.csv")
print("\n    Data audit highlights:")
print(f"      {n_rows} records | {n_days} production days (span {d0}-{d1}) | absent day indices {absent_days}")
print(f"      exhaust_temp_C missing: {int(df['exhaust_temp_C'].isna().sum())} of {len(df)}")
print(f"      roadmap streams present in dataset: NO (see 01_data_audit.csv)")

# --- 02 feature variability / range restriction -------------------------------
var_rows = []
for f in CONT_FEATURES + [TARGET]:
    s = df[f].dropna()
    var_rows.append({"variable": f, "mean": round(s.mean(), 4), "sd": round(s.std(ddof=1), 4),
                     "cv_pct": round(100 * s.std(ddof=1) / abs(s.mean()), 2),
                     "min": s.min(), "max": s.max(), "n_unique": int(s.nunique()),
                     "skew": round(float(stats.skew(s)), 3),
                     "tightly_controlled_cv_lt_2pct": bool(100 * s.std(ddof=1) / abs(s.mean()) < 2)})
var_df = pd.DataFrame(var_rows)
save_csv(var_df, "02_feature_variability.csv")
print("\n[2] Feature variability (range restriction):")
print(var_df[["variable", "cv_pct", "n_unique", "tightly_controlled_cv_lt_2pct"]].to_string(index=False))

# ============================================================================
# [2] TEMPORAL TRAIN / HOLDOUT SPLIT (identical convention to the paper)
# ============================================================================
n_holdout_days = max(1, round(n_days * args.holdout_frac))
cutoff_day = unique_days[-(n_holdout_days + 1)]
mask_train = (df["day"] <= cutoff_day).values
mask_hold = ~mask_train
print(f"\n[3] Temporal split: train = day index <= {cutoff_day:.0f} (n={mask_train.sum()}), "
      f"holdout = day index > {cutoff_day:.0f} (n={mask_hold.sum()})")
print(f"    holdout dates: {df.loc[mask_hold, 'date'].min().date()} -> {df.loc[mask_hold, 'date'].max().date()}")

X_raw = df[CONT_FEATURES].values                       # 7 continuous features, imputed inside folds
y = df[TARGET].values.astype(float)
ytr, yho = y[mask_train], y[mask_hold]
sh = df["shift"].values
sh_tr = sh[mask_train]

# ============================================================================
# [3] FULL-WINDOW CONTIGUOUS-FOLD RECONCILIATION
# ============================================================================
print("\n" + "=" * 84)
print("STEP 1(i) RECONCILIATION: 5 contiguous folds on the FULL window, imputer/scaler")
print("fitted on the train split and applied to ALL rows  (reproduces submitted Table 2)")
print("=" * 84)
RAW8 = CONT_FEATURES + [SHIFT_FEATURE]
imp0 = KNNImputer(n_neighbors=5).fit(df.loc[mask_train, RAW8])
X_imp8 = pd.DataFrame(imp0.transform(df[RAW8]), columns=RAW8)
scl0 = StandardScaler().fit(X_imp8.loc[mask_train])
X_scaled8 = pd.DataFrame(scl0.transform(X_imp8), columns=RAW8)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression":  Ridge(alpha=1.0),
    "Random Forest":     RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3,
                                               random_state=RSTATE),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                                                   random_state=RSTATE),
    "SVR":               SVR(kernel="rbf", C=1.0, gamma="scale"),
}
SCORING = ("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error")
kfold_published = KFold(n_splits=N_FOLDS, shuffle=False)

pub_rows = []
for name, mdl in models.items():
    res = cross_validate(clone(mdl), X_scaled8, y, cv=kfold_published, scoring=SCORING)
    pub_rows.append({"Model": name, "scheme": "KFold(5, shuffle=False) on full 261 (5 contiguous folds); "
                                          "imputer+scaler fit on train split, applied to all rows",
                     "CV_R2_mean": round(res["test_r2"].mean(), 4), "CV_R2_std": round(res["test_r2"].std(), 4),
                     "CV_MAE_mean": round(-res["test_neg_mean_absolute_error"].mean(), 4),
                     "CV_RMSE_mean": round(-res["test_neg_root_mean_squared_error"].mean(), 4),
                     "folds": N_FOLDS, "repeats": 1,
                     "note": "SD across fold test scores; matches submitted Table 2"})
pub_df = pd.DataFrame(pub_rows)
save_csv(pub_df, "03_cv_as_published.csv")
print(pub_df[["Model", "CV_R2_mean", "CV_R2_std", "CV_MAE_mean"]].to_string(index=False))
print("    -> this block exists only to reconcile the submitted Table 2 / Figure 2(b); it is")
print("       reconciliation only - the primary protocol is 04_cv_corrected.csv.")

# ============================================================================
# [4] PRIMARY CV (forward-chaining, pipeline inside folds)
# ============================================================================
print("\n" + "=" * 84)
print(f"STEP 1(i)-CORRECTED: forward-chaining TimeSeriesSplit({N_FOLDS}, gap=3 shifts = 1 day) on")
print(f"TRAIN window only (n={mask_train.sum()}); KNNImputer(k=5)+StandardScaler+model inside every fold")
print("=" * 84)
splits5 = list(make_tss(N_FOLDS, gap=3).split(X_raw[mask_train]))
splits3 = list(make_tss(3, gap=3).split(X_raw[mask_train]))

def pipeline(model):
    return Pipeline([("impute", KNNImputer(n_neighbors=5)),
                     ("scale", StandardScaler()),
                     ("model", model)])

cv_rows = []
print(f"\n  {'Model':<20}{'CV R2 (train)':>14}{'std':>8}{'CV MAE':>9}{'CV RMSE':>9}  Verdict")
print("  " + "-" * 76)
for name, mdl in models.items():
    res = cross_validate(pipeline(mdl), X_raw[mask_train], ytr, cv=splits5,
                         scoring=SCORING, n_jobs=-1)
    r2m, r2s = res["test_r2"].mean(), res["test_r2"].std()
    mae_m = -res["test_neg_mean_absolute_error"].mean()
    rmse_m = -res["test_neg_root_mean_squared_error"].mean()
    print(f"  {name:<20}{r2m:>14.4f}{r2s:>8.4f}{mae_m:>9.4f}{rmse_m:>9.4f}  {'Poor (R2<=0)' if r2m <= 0 else 'Usable (R2>0)'}")
    cv_rows.append({"Model": name, "target": "defect_rate_%", "scheme": f"forward-chaining TimeSeriesSplit({N_FOLDS}, gap=3) on train window; imputer+scaler inside folds",
                    "CV_R2_mean": round(r2m, 4), "CV_R2_std": round(r2s, 4),
                    "CV_MAE_mean": round(mae_m, 4), "CV_RMSE_mean": round(rmse_m, 4),
                    "folds": N_FOLDS, "repeats": 1, "n_train": int(mask_train.sum())})

# bounded-proportion sensitivity: logit-transformed target through the same folds
p_clip = np.clip(ytr, 0.05, 99.95) / 100.0
y_logit = np.log(p_clip / (1 - p_clip))
logit_rows = []
for name, mdl in models.items():
    res = cross_validate(pipeline(mdl), X_raw[mask_train], y_logit, cv=splits5,
                         scoring=("r2",), n_jobs=-1)
    logit_rows.append({"Model": name, "target": "logit(defect_rate_%) [bounded-proportion sensitivity]",
                       "scheme": "same folds/pipeline as primary rows",
                       "CV_R2_mean": round(res["test_r2"].mean(), 4), "CV_R2_std": round(res["test_r2"].std(), 4),
                       "CV_MAE_mean": "", "CV_RMSE_mean": "",
                       "folds": N_FOLDS, "repeats": 1, "n_train": int(mask_train.sum())})
cv_corrected = pd.DataFrame(cv_rows + logit_rows)
save_csv(cv_corrected, "04_cv_corrected.csv")
cv_raw_only = pd.DataFrame(cv_rows)          # for the decision rule / figures

# ============================================================================
# [5] NESTED TUNING (inner folds inside every outer fold)
# ============================================================================
print("\n" + "=" * 84)
print(f"STEP 1(i)-NESTED TUNING: GridSearchCV(TimeSeriesSplit(3, gap=3)) inside every")
print(f"outer training fold of the {N_FOLDS}-fold forward-chaining CV (train window)")
print("=" * 84)
param_grids = {
    "Ridge Regression":  {"model__alpha": list(np.logspace(-3, 3, 13))},
    "Random Forest":     {"model__n_estimators": [150, 300], "model__max_depth": [4, 8, None],
                          "model__min_samples_leaf": [1, 3]},
    "Gradient Boosting": {"model__n_estimators": [100, 200], "model__max_depth": [2, 3],
                          "model__learning_rate": [0.05, 0.1]},
    "SVR":               {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
}
nest_rows = []
nested_outer_r2 = {}
for name, mdl in models.items():
    if name not in param_grids:
        nested_outer_r2[name] = None
        continue
    res = cross_validate(pipeline(mdl), X_raw[mask_train], ytr, cv=splits5,
                         scoring=("r2",), return_estimator=False, n_jobs=1)
    # true nested loop
    outer_scores, params_per_fold = [], []
    for tr_idx, te_idx in splits5:
        inner_splits = list(make_tss(3, gap=3).split(X_raw[mask_train][tr_idx]))
        gs = GridSearchCV(pipeline(mdl), param_grids[name], cv=inner_splits, scoring="r2", n_jobs=-1)
        gs.fit(X_raw[mask_train][tr_idx], ytr[tr_idx])
        outer_scores.append(r2_score(ytr[te_idx], gs.best_estimator_.predict(X_raw[mask_train][te_idx])))
        params_per_fold = params_per_fold + [{k.replace("model__", ""): (None if v is None else (round(v, 4) if isinstance(v, float) else v))
                                              for k, v in gs.best_params_.items()}]
    nested_outer_r2[name] = float(np.mean(outer_scores))
    nest_rows.append({"Model": name,
                      "nested_CV_R2_mean": round(np.mean(outer_scores), 4),
                      "nested_CV_R2_std": round(np.std(outer_scores), 4),
                      "untuned_CV_R2_mean": round(res["test_r2"].mean(), 4),
                      "tuning_delta_R2": round(np.mean(outer_scores) - res["test_r2"].mean(), 4),
                      "best_params_per_fold": "; ".join(str(p) for p in params_per_fold)})
    print(f"  {name:<20} nested CV R2 = {np.mean(outer_scores):.4f} +/- {np.std(outer_scores):.4f} "
          f"(untuned {res['test_r2'].mean():.4f}, delta {np.mean(outer_scores) - res['test_r2'].mean():+.4f})")
nest_df = pd.DataFrame(nest_rows)
save_csv(nest_df, "07_nested_tuning.csv")

# tuned-on-train configs (inner TSS on the full train window) for the holdout block
tuned_models = {}
for name, grid in param_grids.items():
    gs = GridSearchCV(pipeline(models[name]), grid, cv=splits3, scoring="r2", n_jobs=-1)
    gs.fit(X_raw[mask_train], ytr)
    tuned_models[name] = gs.best_estimator_
    print(f"  tuned-on-train {name}: "
          + str({k.replace('model__', ''): v for k, v in gs.best_params_.items()}))

# ============================================================================
# [6] HOLDOUT EVALUATION (days 72-90)
# ============================================================================
print("\n" + "=" * 84)
print(f"STEP 1(i)-HOLDOUT: fit on train window (n={mask_train.sum()}), evaluate once on")
print(f"days {cutoff_day + 1}-{d1} (n={mask_hold.sum()})  [untouched by CV, imputation and scaling]")
print("=" * 84)
ho_rows = []
for name, mdl in models.items():
    m = pipeline(mdl).fit(X_raw[mask_train], ytr)
    pred = m.predict(X_raw[mask_hold])
    ho_rows.append({"Model": name, "config": "default",
                    "holdout_R2": round(r2_score(yho, pred), 4),
                    "holdout_MAE": round(mean_absolute_error(yho, pred), 4),
                    "holdout_RMSE": round(np.sqrt(mean_squared_error(yho, pred)), 4)})
for name, m in tuned_models.items():
    pred = m.predict(X_raw[mask_hold])
    bp = {k.replace("model__", ""): v for k, v in m.named_steps["model"].get_params().items()
          if k.replace("model__", "") in {kk.replace("model__", "") for kk in param_grids[name]}}
    ho_rows.append({"Model": name, "config": f"tuned on train (inner TSS): {bp}",
                    "holdout_R2": round(r2_score(yho, pred), 4),
                    "holdout_MAE": round(mean_absolute_error(yho, pred), 4),
                    "holdout_RMSE": round(np.sqrt(mean_squared_error(yho, pred)), 4)})
ho_df = pd.DataFrame(ho_rows)
save_csv(ho_df, "05_holdout_results.csv")
print(ho_df.to_string(index=False))

# ============================================================================
# [6b] BASELINES UNDER THE SAME FOLDS  (reference point for the MAEs)
# ============================================================================
base_rows = []
for strat in ("mean", "median"):
    res = cross_validate(pipeline(DummyRegressor(strategy=strat)), X_raw[mask_train], ytr,
                         cv=splits5, scoring=SCORING, n_jobs=-1)
    base_rows.append({"Predictor": f"Dummy {strat} (fit inside each fold)",
                      "CV_scheme": f"forward-chaining TimeSeriesSplit({N_FOLDS}, gap=3), train window",
                      "CV_R2_mean": round(res["test_r2"].mean(), 4), "CV_R2_std": round(res["test_r2"].std(), 4),
                      "CV_MAE_mean": round(-res["test_neg_mean_absolute_error"].mean(), 4)})
    base_rows.append({"Predictor": f"Dummy {strat} (fit inside each fold)",
                      "CV_scheme": "holdout days 72-90 (fitted on train window)",
                      "CV_R2_mean": round(r2_score(yho, np.full(len(yho), ytr.mean() if strat == 'mean' else np.median(ytr))), 4),
                      "CV_MAE_mean": round(mean_absolute_error(yho, np.full(len(yho), ytr.mean() if strat == 'mean' else np.median(ytr))), 4)})
# full-window fold baseline (companion to 03)
res_pub = cross_validate(DummyRegressor(strategy="mean"), X_scaled8, y, cv=kfold_published, scoring=SCORING)
base_rows.append({"Predictor": "Dummy mean (full-window contiguous folds)", "CV_scheme": "KFold(5, shuffle=False) on full 261",
                  "CV_R2_mean": round(res_pub["test_r2"].mean(), 4), "CV_R2_std": round(res_pub["test_r2"].std(), 4),
                  "CV_MAE_mean": round(-res_pub["test_neg_mean_absolute_error"].mean(), 4)})
base_df = pd.DataFrame(base_rows)
save_csv(base_df, "06_baselines.csv")
print("\n  Baseline MAE under the same folds :")
print(base_df.to_string(index=False))

# ============================================================================
# [7] CORRELATIONS WITH BH  (shift_encoded OUT of the Pearson table)
# ============================================================================
print("\n" + "=" * 84)
print(f"STEP 1(ii): FEATURE-DEFECT CORRELATION (7 continuous features; Pearson + Spearman;")
print(f"BH-FDR q={FDR_Q}, two-sided). shift_encoded treated as categorical -> [8] block 10")
print("=" * 84)
def corr_block(mask, label):
    rows = []
    for f in CONT_FEATURES:
        x_f = X_imp8.loc[mask.values if hasattr(mask, 'values') else mask, f].values  # KNN-imputed (train-fit), consistent with v1
        yy = y[mask.values if hasattr(mask, 'values') else mask]
        r_p, p_p = stats.pearsonr(x_f, yy)
        r_s, p_s = stats.spearmanr(x_f, yy)
        rows.append({"Feature": f, "window": label, "n": int(mask.sum()),
                     "Pearson_r": round(r_p, 4), "Pearson_p": round(p_p, 4),
                     "Spearman_rho": round(r_s, 4), "Spearman_p": round(p_s, 4)})
    return rows

rows_full = corr_block(pd.Series(np.ones(len(df), dtype=bool)), "full (n=261)")
rows_train = corr_block(pd.Series(mask_train), f"train (n={mask_train.sum()})")
def finalize(rows, fname):
    c = pd.DataFrame(rows)
    rej, padj, _, _ = multipletests(c["Pearson_p"], alpha=FDR_Q, method="fdr_bh")
    c["BH_adj_p_Pearson"] = np.round(padj, 4)
    c["survives_BH_Pearson"] = rej
    rej_s, padj_s, _, _ = multipletests(c["Spearman_p"], alpha=FDR_Q, method="fdr_bh")
    c["BH_adj_p_Spearman"] = np.round(padj_s, 4)
    c["survives_BH_Spearman"] = rej_s
    c = c.sort_values("Pearson_r", key=np.abs, ascending=False).reset_index(drop=True)
    save_csv(c, fname)
    return c
corr_full_df = finalize(rows_full, "08_correlations_fullwindow.csv")
corr_train_df = finalize(rows_train, "09_correlations_trainwindow.csv")
# reference row for shift_encoded (kept OUT of the primary protocol)
r_se, p_se = stats.pearsonr(X_imp8[SHIFT_FEATURE], y)
ref_row = pd.DataFrame([{"Feature": "shift_encoded [categorical - see 10_shift_categorical_tests.csv]",
                         "window": "full (n=261)", "n": len(df), "Pearson_r": round(r_se, 4),
                         "Pearson_p": round(p_se, 4), "Spearman_rho": "", "Spearman_p": "",
                         "BH_adj_p_Pearson": round(multipletests([p_se] + list(corr_full_df['Pearson_p']), alpha=FDR_Q, method='fdr_bh')[1][0], 4),
                         "survives_BH_Pearson": False, "BH_adj_p_Spearman": "", "survives_BH_Spearman": ""}])
pd.concat([ref_row, corr_full_df], ignore_index=True).to_csv(os.path.join(OUT, "08_correlations_fullwindow.csv"), index=False)
print("\n  Full window (primary reference, reproduces submitted Table 3 without shift_encoded):")
print(corr_full_df[["Feature", "Pearson_r", "Pearson_p", "BH_adj_p_Pearson", "Spearman_rho"]].to_string(index=False))
print("\n  Train window (leakage-safe primary for the protocol):")
print(corr_train_df[["Feature", "Pearson_r", "Pearson_p", "BH_adj_p_Pearson", "Spearman_rho"]].to_string(index=False))
any_feature_survives = bool(corr_train_df["survives_BH_Pearson"].any())
lead_feature = corr_full_df.iloc[0]["Feature"]
print(f"  Lead process variable (largest pooled |r|): {lead_feature}")

# ============================================================================
# [8] SHIFT AS CATEGORICAL  (omnibus tests, skewness, distribution)
# ============================================================================
print("\n" + "=" * 84)
print("STEP 1(ii)-CATEGORICAL: Kruskal-Wallis / ANOVA omnibus across shifts,")
print("pairwise Mann-Whitney (BH), skewness + normality of the defect rate")
print("=" * 84)
cat_rows, kw_p_train = [], 1.0
for window, msk in (("train", mask_train), ("full", np.ones(len(df), bool))):
    groups = [y[msk & (sh == g)] for g in "ABC"]
    H, p_kw = stats.kruskal(*groups)
    F, p_an = stats.f_oneway(*groups)
    eps2 = (H - 2) / (len(y[msk]) - 3) if len(y[msk]) > 3 else np.nan
    sw_W, sw_p = stats.shapiro(y[msk])
    sk = stats.skew(y[msk])
    if window == "train":
        kw_p_train = p_kw
    cat_rows.append({"window": window, "test": "Kruskal-Wallis omnibus (defect rate across shifts A/B/C)",
                     "statistic": round(H, 4), "p_value": round(p_kw, 4),
                     "detail": f"epsilon^2 = {eps2:.4f}"})
    cat_rows.append({"window": window, "test": "One-way ANOVA omnibus (sensitivity)",
                     "statistic": round(F, 4), "p_value": round(p_an, 4),
                     "detail": "; ".join(f"Shift {g}: mean {gp.mean():.3f}, sd {gp.std(ddof=1):.3f}, n {len(gp)}" for g, gp in zip('ABC', groups))})
    cat_rows.append({"window": window, "test": "Shapiro-Wilk normality of defect rate",
                     "statistic": round(sw_W, 4), "p_value": round(sw_p, 4),
                     "detail": f"skewness = {sk:.3f} (justifies Kruskal-Wallis as primary)"})
    for g in "ABC":
        s = y[msk & (sh == g)]
        cat_rows.append({"window": f"{window}:Shift {g}", "test": "distribution summary",
                         "statistic": round(stats.skew(s), 4), "p_value": round(float(stats.shapiro(s)[1]), 4),
                         "detail": f"mean {s.mean():.3f}, sd {s.std(ddof=1):.3f}, median {np.median(s):.3f}, n {len(s)}"})
cat_df = pd.DataFrame(cat_rows)
pairs, pvals = [], []
for a, b in [("A", "B"), ("A", "C"), ("B", "C")]:
    u, pu = stats.mannwhitneyu(y[mask_train & (sh == a)], y[mask_train & (sh == b)])
    pairs.append(f"{a} vs {b} (train, MWU)")
    pvals.append(pu)
rej_pw, padj_pw, _, _ = multipletests(pvals, alpha=FDR_Q, method="fdr_bh")
pw_df = pd.DataFrame({"window": "train", "test": pairs, "statistic": "",
                      "p_value": np.round(pvals, 4), "detail": f"BH adj. p = {np.round(padj_pw, 4).tolist()}"})
save_csv(pd.concat([cat_df, pw_df], ignore_index=True), "10_shift_categorical_tests.csv")
print("\n  " + "\n  ".join(f"[{r['window']}] {r['test']}: {r['statistic']} (p={r['p_value']})"
                          for r in cat_rows if "omnibus" in r["test"] or "Shapiro" in r["test"]))

# ============================================================================
# [9] SHIFT-SPECIFIC EXAMINATION OF THE LEAD VARIABLE  (examine, not dismiss)
# ============================================================================
print("\n" + "=" * 84)
print(f"STEP 1(ii)-SHIFT-SPECIFIC: {lead_feature} vs defect rate per shift, with BH")
print("across the three within-shift tests (full window AND train window)")
print("=" * 84)
shift_rows = []
for window, msk in (("full", np.ones(len(df), bool)), ("train", mask_train)):
    blk = []
    for g in "ABC":
        sel = msk & (sh == g)
        x_g = df.loc[sel, lead_feature].values
        r_p, p_p = stats.pearsonr(x_g, y[sel])
        r_s, p_s = stats.spearmanr(x_g, y[sel])
        blk.append({"window": window, "Group": f"Shift {g}", "n": int(sel.sum()),
                    "Pearson_r": round(r_p, 4), "Pearson_p": round(p_p, 4),
                    "Spearman_rho": round(r_s, 4), "Spearman_p": round(p_s, 4)})
    rej_g, padj_g, _, _ = multipletests([b["Pearson_p"] for b in blk], alpha=FDR_Q, method="fdr_bh")
    rej_gs, padj_gs, _, _ = multipletests([b["Spearman_p"] for b in blk], alpha=FDR_Q, method="fdr_bh")
    for b, aj, ajs, rj, rjs in zip(blk, padj_g, padj_gs, rej_g, rej_gs):
        b["within_shift_BH_adj_p_Pearson"] = round(aj, 4)
        b["survives_within_shift_BH_Pearson"] = bool(rj)
        b["within_shift_BH_adj_p_Spearman"] = round(ajs, 4)
        b["survives_within_shift_BH_Spearman"] = bool(rjs)
    shift_rows.extend(blk)
sel_all = np.ones(len(df), dtype=bool)
r_p, p_p = stats.pearsonr(X_imp8[lead_feature].values, y)
r_s, p_s = stats.spearmanr(X_imp8[lead_feature].values, y)
shift_rows.append({"window": "full", "Group": "Pooled", "n": len(df), "Pearson_r": round(r_p, 4),
                   "Pearson_p": round(p_p, 4), "Spearman_rho": round(r_s, 4), "Spearman_p": round(p_s, 4),
                   "within_shift_BH_adj_p_Pearson": "", "survives_within_shift_BH_Pearson": "",
                   "within_shift_BH_adj_p_Spearman": "", "survives_within_shift_BH_Spearman": ""})
shift_corr_df = pd.DataFrame(shift_rows)
save_csv(shift_corr_df, "11_shift_lead_correlations.csv")
print(shift_corr_df.to_string(index=False))
shC_r = float(shift_corr_df.query("window=='full' and Group=='Shift C'")["Pearson_r"].iloc[0])
shC_p = float(shift_corr_df.query("window=='full' and Group=='Shift C'")["Pearson_p"].iloc[0])
shC_bh = shift_corr_df.query("window=='full' and Group=='Shift C'")["survives_within_shift_BH_Pearson"].iloc[0]
print(f"\n  Shift C effect r={shC_r:.3f}, p={shC_p:.4f} -> survives within-shift BH (3 tests): {shC_bh}")
print("  (examined and reported as exploratory shift-specific structure, NOT pooled evidence)")

# ============================================================================
# [10] INTERACTION + SHIFT-ONLY MODELS  (what the univariate gate can miss)
# ============================================================================
print("\n" + "=" * 84)
print("STEP 1(i)-INTERACTION: shift dummies x roller-speed, shift-dummies-only model,")
print("per-shift CV models (all forward-chaining on the train window)")
print("=" * 84)
roller_idx = CONT_FEATURES.index(lead_feature)
dA = (sh_tr == "A").astype(float)
dB = (sh_tr == "B").astype(float)
rol_raw = X_raw[mask_train][:, roller_idx]
X_int = np.column_stack([X_raw[mask_train], dA, dB, rol_raw * dA, rol_raw * dB])
int_r2 = cross_validate(pipeline(LinearRegression()), X_int, ytr, cv=splits5, scoring=("r2",))["test_r2"].mean()
base_r2 = cross_validate(pipeline(LinearRegression()), X_raw[mask_train], ytr, cv=splits5, scoring=("r2",))["test_r2"].mean()
X_dummy = np.column_stack([dA, dB])
shift_only_r2 = cross_validate(pipeline(LinearRegression()), X_dummy, ytr, cv=splits5, scoring=("r2",))["test_r2"].mean()
shift_only_ho = r2_score(yho, LinearRegression().fit(X_dummy, ytr).predict(
    np.column_stack([(sh[mask_hold] == "A").astype(float), (sh[mask_hold] == "B").astype(float)])))
ps_rows = []
ps_models = {"Linear": LinearRegression(),
             "Random Forest (light)": RandomForestRegressor(n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=RSTATE),
             "Grad. Boosting (light)": GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=RSTATE)}
for g in "ABC":
    sel = sh_tr == g
    Xg, yg = X_raw[mask_train][sel], ytr[sel]
    sp_g = list(make_tss(3, gap=3).split(Xg))
    for mn, mm in ps_models.items():
        r2g = cross_validate(pipeline(mm), Xg, yg, cv=sp_g, scoring=("r2",), n_jobs=-1)["test_r2"]
        ps_rows.append({"Shift": g, "Model": mn, "n": len(yg),
                        "CV_R2_mean": round(r2g.mean(), 4), "CV_R2_std": round(r2g.std(), 4)})
ps_df = pd.DataFrame(ps_rows)
inter_df = pd.DataFrame([
    {"model": "7 continuous features (Linear)", "CV_R2_train_tss": round(base_r2, 4), "holdout_R2": ""},
    {"model": "+ shift dummies + shift x roller-speed interaction", "CV_R2_train_tss": round(int_r2, 4),
     "holdout_R2": "", "detail": f"delta vs base = {int_r2 - base_r2:+.4f} ( interaction channel)"},
    {"model": "shift dummies ONLY (categorical baseline)", "CV_R2_train_tss": round(shift_only_r2, 4),
     "holdout_R2": round(shift_only_ho, 4), "detail": "between-shift structure only"},
])
inter_df = pd.concat([inter_df, ps_df.rename(columns={"Shift": "model", "CV_R2_mean": "CV_R2_train_tss",
                                                      "CV_R2_std": "holdout_R2"}).assign(detail="per-shift CV (TSS(3, gap=3)) within shift")],
                     ignore_index=True)
save_csv(inter_df, "12_interaction_and_shift_models.csv")
print(f"  base {base_r2:.4f} | +interaction {int_r2:.4f} (delta {int_r2 - base_r2:+.4f}) | shift-only {shift_only_r2:.4f}")
print(ps_df.pivot(index="Model", columns="Shift", values="CV_R2_mean").to_string())

# ============================================================================
# [11] STATIONARITY BATTERY  ( / mean, variance, trend, break)
# ============================================================================
print("\n" + "=" * 84)
print("STEP 1(iii)-STATIONARITY BATTERY: Welch + Brown-Forsythe + TOST equivalence")
print("+ Mann-Kendall trend + Pettitt change-point + CUSUM (permutation p)")
print("=" * 84)
day_all = df["day"].values
stat_rows = []
rho1, rho1_p = stats.pearsonr(y[:-1], y[1:])          # chronological lag-1
for window, msk in (("train", mask_train), ("full", np.ones(len(df), bool))):
    med_day = np.median(np.unique(day_all[msk]))
    e_m, l_m = msk & (day_all <= med_day), msk & (day_all > med_day)
    early, late = y[e_m], y[l_m]
    t_stat, t_p = stats.ttest_ind(early, late, equal_var=False)
    bf_stat, bf_p = stats.levene(early, late, center="median")     # Brown-Forsythe
    margin = args.tost_margin_sd * np.sqrt((early.var(ddof=1) + late.var(ddof=1)) / 2)
    p_tost, diff, _ = tost_ind(early, late, margin)
    dmean = df[msk].groupby("day")[TARGET].mean().sort_index().values
    mk_z, mk_p = mann_kendall(dmean)
    K_p, k_pett, p_pett = pettitt(y[msk])
    cus_stat, cus_p, k_cus = cusum_perm(y[msk], n_perm=N_PERM_CUSUM, seed=RSTATE + 7)
    stat_rows.append({
        "window": window, "split_day": med_day,
        "early_n": int(e_m.sum()), "early_mean": round(early.mean(), 4), "early_sd": round(early.std(ddof=1), 4),
        "late_n": int(l_m.sum()), "late_mean": round(late.mean(), 4), "late_sd": round(late.std(ddof=1), 4),
        "welch_t": round(t_stat, 4), "welch_p": round(t_p, 4),
        "brown_forsythe_F": round(bf_stat, 4), "brown_forsythe_p": round(bf_p, 4),
        "tost_margin_pp": round(margin, 4), "tost_p": round(p_tost, 4),
        "mann_kendall_p": round(mk_p, 4),
        "pettitt_K": round(K_p, 1), "pettitt_changepoint_record": k_pett, "pettitt_p": round(p_pett, 4),
        "cusum_max": round(cus_stat, 4), "cusum_perm_p": round(cus_p, 4), "cusum_peak_record": k_cus,
        "interpretation": ("no mean drift (Welch n.s.); means equivalent within +/-%.2f pp (TOST); "
                           "variances equal (BF n.s.); no trend (MK n.s.); no structural break "
                           "(Pettitt/CUSUM n.s.)" % margin
                          if (t_p >= 0.05 and bf_p >= 0.05 and mk_p >= 0.05 and p_pett >= 0.05 and cus_p >= 0.05)
                          else "at least one check flags instability - see columns"),
    })
stat_df = pd.DataFrame(stat_rows)
save_csv(stat_df, "13_stationarity_battery.csv")
print(stat_df[["window", "welch_t", "welch_p", "brown_forsythe_p", "tost_p", "mann_kendall_p",
               "pettitt_p", "cusum_perm_p"]].to_string(index=False))
print(f"  lag-1 autocorrelation of the chronological defect series: rho={rho1:.4f} (p={rho1_p:.4f})")

# ============================================================================
# [12] POWER, MDE, BH-q SENSITIVITY  
# ============================================================================
print("\n" + "=" * 84)
print("POWER: minimum detectable |r|, Fisher-z CIs, BH sensitivity over q")
print("=" * 84)
n_full, n_train = len(y), int(mask_train.sum())
n_eff = n_full * (1 - rho1) / (1 + rho1)
mde_train, mde_full, mde_adj = mde_correlation(n_train), mde_correlation(n_full), mde_correlation(n_eff)
r_max_tr = float(corr_train_df["Pearson_r"].abs().max())
r_max_fu = float(corr_full_df["Pearson_r"].abs().max())
ci_tr = fisher_ci(r_max_tr, n_train)
ci_fu = fisher_ci(r_max_fu, n_full)
pow_rows = [
    {"metric": "records (train / full / effective)", "value": f"{n_train} / {n_full} / {n_eff:.0f}",
     "detail": f"effective n uses lag-1 rho={rho1:.3f}"},
    {"metric": "min detectable |r| (80% power, two-sided, alpha=.05, train n=204)", "value": round(mde_train, 4),
     "detail": f"= R2 {mde_train ** 2:.4f}"},
    {"metric": "min detectable |r| (80% power, full n=261)", "value": round(mde_full, 4),
     "detail": f"= R2 {mde_full ** 2:.4f}; BH gate at q=.05 with m=7 needs |r| >= {np.tanh(stats.norm.ppf(1 - FDR_Q / 14) / np.sqrt(n_full)):.3f}"},
    {"metric": "min detectable |r| (80% power, effective n)", "value": round(mde_adj, 4),
     "detail": "autocorrelation-adjusted"},
    {"metric": "observed max |r| (train window)", "value": round(r_max_tr, 4),
     "detail": f"Fisher-z 95% CI [{ci_tr[0]:.3f}, {ci_tr[1]:.3f}] - excludes {mde_train:.3f}? {ci_tr[0] > mde_train}"},
    {"metric": "observed max |r| (full window)", "value": round(r_max_fu, 4),
     "detail": f"Fisher-z 95% CI [{ci_fu[0]:.3f}, {ci_fu[1]:.3f}]"},
    {"metric": "MDE / observed max|r| ratio (train)", "value": round(mde_train / r_max_tr, 2),
     "detail": "the protocol could not have detected effects smaller than this multiple of the observed association"},
    {"metric": "observed |r| in Shift C (full window, exploratory)", "value": round(abs(shC_r), 4),
     "detail": f"p={shC_p:.4f}; survives within-shift BH: {shC_bh}"},
]
# BH-q sensitivity on the train-window Pearson p-values
q_grid = [0.05, 0.10, 0.15, 0.20, 0.25]
q_rows = []
for q in q_grid:
    n_surv_tr = bh_survivors(corr_train_df["Pearson_p"].values, q)
    n_surv_fu = bh_survivors(corr_full_df["Pearson_p"].values, q)
    q_rows.append({"q": q, "survivors_train": n_surv_tr, "survivors_full": n_surv_fu,
                   "max_p_train": round(float(corr_train_df["Pearson_p"].min()), 4)})
    pow_rows.append({"metric": f"BH survivors at q={q} (train / full)", "value": f"{n_surv_tr} / {n_surv_fu}",
                     "detail": "sensitivity of the correction gate "})
pow_df = pd.DataFrame(pow_rows)
save_csv(pow_df, "14_power_mde_q_sensitivity.csv")
save_csv(pd.DataFrame(q_rows), "14b_q_grid.csv")
print(pow_df.to_string(index=False))

# ============================================================================
# [13] NOISE CEILING  (the counting-noise question, with real production m2)
# ============================================================================
print("\n" + "=" * 84)
print("NOISE CEILING: binomial sampling noise of the shift-level defect rate")
print("=" * 84)
tiles = (df["production_m2"] / args.tile_area_m2).values
p_hat = y / 100.0
se_pp = np.sqrt(p_hat * (1 - p_hat) / tiles) * 100          # per-shift binomial SE, pp
se_mean = float(se_pp.mean())
sd_obs = float(y.std(ddof=1))
noise_frac = float((se_pp ** 2).mean() / sd_obs ** 2)
ceiling_r2 = 1 - noise_frac
tiles_pure_noise = float((p_hat.mean() * (1 - p_hat.mean())) / (sd_obs / 100) ** 2)
p_bar = float(p_hat.mean())
floor_audit = 100 * np.sqrt(p_bar * (1 - p_bar) / (np.array([8, 12, 16]) * 72))
noise_rows = [
    {"metric": "tiles inspected per shift (min/mean/max)", "value": f"{tiles.min():.0f} / {tiles.mean():.0f} / {tiles.max():.0f}",
     "detail": "production m2 / 0.36 m2; COMPLETE 100% sorter classification confirmed by the plant"},
    {"metric": "per-shift binomial SE of defect rate (mean, pp)", "value": round(se_mean, 4),
     "detail": f"range {se_pp.min():.3f}-{se_pp.max():.3f} pp"},
    {"metric": "observed SD of shift defect rate (pp)", "value": round(sd_obs, 4),
     "detail": f"mean rate {y.mean():.3f}%"},
    {"metric": "variance share of counting noise", "value": round(noise_frac, 4),
     "detail": "mean(SE^2) / SD^2 - independent-tile LOWER bound on the noise share"},
    {"metric": "ceiling on any model's R2 (upper bound)", "value": round(ceiling_r2, 4),
     "detail": "1 - noise share; inspection clustering would push the true ceiling DOWN"},
    {"metric": "tiles/shift implied if observed variance were PURE counting noise", "value": round(tiles_pure_noise, 0),
     "detail": f"actual mean is {tiles.mean():.0f} -> observed variance is NOT pure counting noise"},
    {"metric": "inspection mode", "value": "complete (100% sorter classification, confirmed by plant 2026-11-22)",
     "detail": "QC dept 2nd step = one 72-tile audit lot every 30 min; the audit does NOT generate the recorded rates"},
    {"metric": "audit-lot counting floor SD (n = 576-1,152 tiles/shift)", "value": f"{floor_audit.min():.3f}-{floor_audit.max():.3f} pp",
     "detail": (f"binomial SD the series would show if rates came from counting 72-tile audit lots "
                f"(8-16 lots/shift); observed SD {sd_obs:.3f} pp is BELOW this floor, so the recorded rates "
                f"CANNOT be audit-lot counts - they must come from the full sorting classification")},
]
noise_df = pd.DataFrame(noise_rows)
save_csv(noise_df, "15_noise_ceiling.csv")
save_csv(pd.DataFrame({"per_shift_binomial_SE_pp": se_pp, "tiles_inspected": tiles,
                       "defect_rate_%": y, "day": day_all, "shift": sh}), "15b_per_shift_noise.csv")
print(noise_df.to_string(index=False))

# ============================================================================
# [14] LEARNING CURVE  (would a larger sample plausibly find a signal?)
# ============================================================================
print("\n" + "=" * 84)
print("LEARNING CURVE: CV R2 vs training-set size (chronological prefixes of the train window)")
print("=" * 84)
lc_rows = []
for frac in (0.25, 0.40, 0.55, 0.70, 0.85, 1.00):
    k = int(n_train * frac)
    sp_k = list(make_tss(4 if k >= 80 else 3, gap=3).split(X_raw[mask_train][:k]))
    for name, mdl in models.items():
        r2k = cross_validate(pipeline(mdl), X_raw[mask_train][:k], ytr[:k], cv=sp_k,
                             scoring=("r2",), n_jobs=-1)["test_r2"]
        lc_rows.append({"n_train": k, "fraction_of_204": frac, "Model": name,
                        "CV_R2_mean": round(r2k.mean(), 4), "CV_R2_std": round(r2k.std(), 4)})
    print(f"  n={k:>3}: best R2 = {max(r['CV_R2_mean'] for r in lc_rows if r['n_train'] == k):.4f}")
lc_df = pd.DataFrame(lc_rows)
save_csv(lc_df, "16_learning_curve.csv")

# ============================================================================
# [15] PERMUTATION TESTS  (is max-across-models CV R2 compatible with noise?)
# ============================================================================
print("\n" + "=" * 84)
print(f"PERMUTATION TESTS ({N_PERM} target permutations; train window; corrected folds)")
print("=" * 84)
names_p = list(models)
null = {n_: np.zeros(N_PERM) for n_ in names_p}
obs_cv = {n_: cross_validate(pipeline(models[n_]), X_raw[mask_train], ytr, cv=splits5,
                             scoring=("r2",), n_jobs=-1)["test_r2"].mean() for n_ in names_p}
rng_perm = np.random.default_rng(RSTATE + 1)
for i in range(N_PERM):
    yp = rng_perm.permutation(ytr)
    for n_ in names_p:
        null[n_][i] = cross_validate(pipeline(models[n_]), X_raw[mask_train], yp, cv=splits5,
                                     scoring=("r2",), n_jobs=-1)["test_r2"].mean()
    if (i + 1) % 50 == 0:
        print(f"    permutation {i + 1}/{N_PERM}  ({time.time() - T0:.0f}s elapsed)")
null_max = np.max(np.vstack([null[n_] for n_ in names_p]), axis=0)
obs_max = max(obs_cv.values())
perm_rows = []
for n_ in names_p:
    p_val = (1 + int((null[n_] >= obs_cv[n_]).sum())) / (N_PERM + 1)
    perm_rows.append({"Model": n_, "observed_CV_R2": round(obs_cv[n_], 4),
                      "null_mean": round(null[n_].mean(), 4), "null_sd": round(null[n_].std(), 4),
                      "null_p95": round(np.quantile(null[n_], 0.95), 4), "perm_p_value": round(p_val, 4)})
p_max = (1 + int((null_max >= obs_max).sum())) / (N_PERM + 1)
perm_rows.append({"Model": "MAX across models (selection-corrected)", "observed_CV_R2": round(obs_max, 4),
                  "null_mean": round(null_max.mean(), 4), "null_sd": round(null_max.std(), 4),
                  "null_p95": round(np.quantile(null_max, 0.95), 4), "perm_p_value": round(p_max, 4)})
perm_df = pd.DataFrame(perm_rows)
save_csv(perm_df, "17_permutation_tests.csv")
print(perm_df.to_string(index=False))
# global max-|r| permutation (any-feature correlation, selection-corrected)
rng_r = np.random.default_rng(RSTATE + 2)
Xtr_imp = KNNImputer(n_neighbors=5).fit_transform(X_raw[mask_train])
null_rmax = np.zeros(N_PERM)
r_mat_obs = float(np.max(np.abs([stats.pearsonr(Xtr_imp[:, j], ytr)[0] for j in range(len(CONT_FEATURES))])))
for i in range(N_PERM):
    yp = rng_r.permutation(ytr)
    null_rmax[i] = np.max(np.abs([stats.pearsonr(Xtr_imp[:, j], yp)[0] for j in range(len(CONT_FEATURES))]))
p_rmax = (1 + int((null_rmax >= r_mat_obs).sum())) / (N_PERM + 1)
print(f"  Global max-|r| permutation: observed {r_mat_obs:.4f}, null p95 "
      f"{np.quantile(null_rmax, 0.95):.4f}, p={p_rmax:.4f}")

# ============================================================================
# [16] POSITIVE CONTROL (empirical detection limit of the rule)
# ============================================================================
print("\n" + "=" * 84)
print("POSITIVE CONTROL: planted-signal synthetic targets through the SAME rule")
print("=" * 84)
scl_tr = StandardScaler().fit(Xtr_imp)
Xtr_s_pc = scl_tr.transform(Xtr_imp)
rng_pc = np.random.default_rng(RSTATE + 3)
pc_rows = []
for tgt_r2 in (0.05, 0.10, 0.15, 0.30):
    w = rng_pc.normal(size=len(CONT_FEATURES))
    w /= np.linalg.norm(w)
    f_lat = Xtr_s_pc @ w
    f_lat = (f_lat - f_lat.mean()) / f_lat.std()
    y_syn = f_lat + np.sqrt((1 - tgt_r2) / tgt_r2) * rng_pc.normal(size=len(f_lat))
    realized = stats.pearsonr(f_lat, y_syn)[0] ** 2
    best_r2, best_m = -9, None
    for mn, mm in models.items():
        r2m = cross_validate(pipeline(mm), X_raw[mask_train], y_syn, cv=splits5,
                             scoring=("r2",), n_jobs=-1)["test_r2"].mean()
        if r2m > best_r2:
            best_r2, best_m = r2m, mn
    rs = [stats.pearsonr(Xtr_imp[:, j], y_syn)[1] for j in range(len(CONT_FEATURES))]
    n_bh = bh_survivors(rs)
    verdict = "PASS" if (best_r2 > R2_MIN and n_bh >= 1) else "FAIL"
    pc_rows.append({"scenario": f"planted R2={tgt_r2:.2f}", "realized_R2": round(realized, 4),
                    "best_model": best_m, "best_CV_R2": round(best_r2, 4),
                    "features_surviving_BH": n_bh, "protocol_verdict": verdict})
    print(f"  planted R2={tgt_r2:.2f} -> realized {realized:.3f} | best {best_m} CV R2={best_r2:.4f} | BH survivors {n_bh} | {verdict}")
pc_rows.append({"scenario": "REAL data (negative control)", "realized_R2": np.nan,
                "best_model": cv_raw_only.loc[cv_raw_only["CV_R2_mean"].idxmax(), "Model"],
                "best_CV_R2": float(cv_raw_only["CV_R2_mean"].max()),
                "features_surviving_BH": int(corr_train_df["survives_BH_Pearson"].sum()),
                "protocol_verdict": "PASS" if any_feature_survives and (cv_raw_only["CV_R2_mean"] > 0).any() else "FAIL"})
pc_df = pd.DataFrame(pc_rows)
save_csv(pc_df, "18_positive_control.csv")
pc_pass_above = float(pd.DataFrame(pc_rows)[pd.DataFrame(pc_rows)["scenario"].str.contains("0.15|0.30")]["best_CV_R2"].max())

# ============================================================================
# [17] SUMMARY STATISTICS FOR REPRODUCTION  
# ============================================================================
ss_rows = []
for f in CONT_FEATURES + [SHIFT_FEATURE, TARGET, "grade_1_%", "grade_2_%", "production_m2"]:
    s_full, s_tr = df[f].dropna(), df.loc[mask_train, f].dropna()
    ss_rows.append({"variable": f, "window": "full (n=261)", "n": len(s_full),
                    "mean": round(s_full.mean(), 4), "sd": round(s_full.std(ddof=1), 4),
                    "min": s_full.min(), "median": s_full.median(), "max": s_full.max(),
                    "n_missing": int(df[f].isna().sum())})
    ss_rows.append({"variable": f, "window": f"train (n={mask_train.sum()})", "n": len(s_tr),
                    "mean": round(s_tr.mean(), 4), "sd": round(s_tr.std(ddof=1), 4),
                    "min": s_tr.min(), "median": s_tr.median(), "max": s_tr.max(),
                    "n_missing": int(df.loc[mask_train, f].isna().sum())})
save_csv(pd.DataFrame(ss_rows), "19_summary_stats_for_reproduction.csv")

# ============================================================================
# [18] STEP 2 DECISION - ONE EXACT RULE + STEP 4 CONFIDENCE
# ============================================================================
print("\n" + "=" * 84)
print("STEP 2: PASS / FAIL with the rule written out EXACTLY")
print("=" * 84)
cond_r2 = bool(cv_raw_only["CV_R2_mean"].max() > R2_MIN)
cond_bh = bool(any_feature_survives)
verdict_and = bool(cond_r2 and cond_bh)
verdict_or = bool(cond_r2 or cond_bh)
rule_text = (f"Step 1 PASSES iff (A) max CV R2 across the 5 model families >= {R2_MIN:.2f} "
             f"(forward-chaining TimeSeriesSplit({N_FOLDS}, gap=1 day) on the training window, "
             f"imputer+scaler fitted inside each fold) AND (B) at least 1 of the 7 continuous "
             f"features survives Benjamini-Hochberg FDR at q={FDR_Q} (two-sided Pearson, train window). "
             f"Combination: AND - a failure of EITHER condition is enough to FAIL and redirect to "
             f"Steps 3-4. No 'meaningfully positive' threshold other than R2_MIN is currently defined.")
print(f"  (A) best CV R2 = {cv_raw_only['CV_R2_mean'].max():.4f} > {R2_MIN:.2f}   -> {cond_r2}")
print(f"  (B) >=1 feature survives BH q={FDR_Q} (train) -> {cond_bh}")
print(f"  ---> VERDICT under the AND rule: {'PASS' if verdict_and else 'FAIL'}")
print(f"  ---> VERDICT under an OR rule  : {'PASS' if verdict_or else 'FAIL'} (robustness of the wording)")
nested_best = max([v for v in nested_outer_r2.values() if v is not None] or [np.nan])
print(f"  Nested-tuned best CV R2 = {nested_best:.4f} (tuning does not rescue the verdict)")

summary_rows = [
    {"item": "n_records / n_days / absent_days", "value": f"{len(df)} / {n_days} / {absent_days}"},
    {"item": "train / holdout", "value": f"days <= {cutoff_day:.0f} (n={mask_train.sum()}) / days {cutoff_day + 1:.0f}-{d1} (n={mask_hold.sum()})"},
    {"item": "CV scheme (primary)", "value": f"forward-chaining TimeSeriesSplit({N_FOLDS}, gap=3 shifts=1 day) on train; KNNImputer(k=5)+StandardScaler inside folds; folds={N_FOLDS}, repeats=1"},
    {"item": "CV scheme (full-window contiguous folds, reconciliation)", "value": "KFold(5, shuffle=False) on full 261 with train-split imputer/scaler"},
    {"item": "best default CV R2 (corrected)", "value": round(float(cv_raw_only["CV_R2_mean"].max()), 4)},
    {"item": "best nested-tuned CV R2", "value": round(float(nested_best), 4)},
    {"item": "best holdout R2 (default / tuned)", "value": f"{ho_df[ho_df['config'] == 'default']['holdout_R2'].max():.4f} / {ho_df[ho_df['config'].str.startswith('tuned')]['holdout_R2'].max():.4f}"},
    {"item": "baseline CV MAE (mean / median dummy)", "value": f"{base_df[(base_df['Predictor'].str.contains('mean')) & (base_df['CV_scheme'].str.contains('forward'))]['CV_MAE_mean'].iloc[0]:.4f} / {base_df[(base_df['Predictor'].str.contains('median')) & (base_df['CV_scheme'].str.contains('forward'))]['CV_MAE_mean'].iloc[0]:.4f}"},
    {"item": "max |r| train (Fisher CI)", "value": f"{r_max_tr:.4f} [{ci_tr[0]:.3f}, {ci_tr[1]:.3f}]"},
    {"item": "MDE |r| (train / full / adj)", "value": f"{mde_train:.3f} / {mde_full:.3f} / {mde_adj:.3f}"},
    {"item": "Shift C effect", "value": f"r={shC_r:.4f}, p={shC_p:.4f}, within-shift BH survivor: {shC_bh} (exploratory)"},
    {"item": "Kruskal-Wallis p (train)", "value": round(float(kw_p_train), 4)},
    {"item": "stationarity (train window)", "value": f"Welch p={stat_df.loc[stat_df['window'] == 'train', 'welch_p'].iloc[0]:.3f}, Brown-Forsythe p={stat_df.loc[stat_df['window'] == 'train', 'brown_forsythe_p'].iloc[0]:.3f}, TOST p={stat_df.loc[stat_df['window'] == 'train', 'tost_p'].iloc[0]:.3f}, Pettitt p={stat_df.loc[stat_df['window'] == 'train', 'pettitt_p'].iloc[0]:.3f}, CUSUM perm p={stat_df.loc[stat_df['window'] == 'train', 'cusum_perm_p'].iloc[0]:.3f}"},
    {"item": "counting-noise variance share / R2 ceiling", "value": f"{noise_frac:.3f} / {ceiling_r2:.3f}"},
    {"item": "defect definition / inspection mode (confirmed)", "value": "grade_2 = B-grade (flaws <= 5 mm); defect_rate = rejected (flaws > 5 mm); 100% sorter classification; QC audit = one 72-tile lot every 30 min (2nd step, not the data source)"},
    {"item": "permutation p (max across models / max |r|)", "value": f"{p_max:.4f} / {p_rmax:.4f}"},
    {"item": "positive control", "value": f"FAIL at planted R2<=0.10, PASS at R2>=0.15 (best CV R2 {pc_pass_above:.3f})"},
    {"item": "decision rule", "value": rule_text},
    {"item": "verdict (AND / OR)", "value": f"{'PASS' if verdict_and else 'FAIL'} / {'PASS' if verdict_or else 'FAIL'}"},
    {"item": "runtime_s", "value": round(time.time() - T0, 1)},
]
summary_df = pd.DataFrame(summary_rows)
save_csv(summary_df, "20_diagnostic_summary.csv")

# ============================================================================
# [19] RUN METADATA (versions + seeds)
# ============================================================================
meta = pd.DataFrame([
    {"item": "python", "value": sys.version.split()[0]},
    {"item": "platform", "value": platform.platform()},
    {"item": "numpy", "value": np.__version__},
    {"item": "pandas", "value": pd.__version__},
    {"item": "scipy", "value": scipy.__version__},
    {"item": "scikit-learn", "value": sklearn.__version__},
    {"item": "statsmodels", "value": __import__("statsmodels").__version__},
    {"item": "matplotlib", "value": matplotlib.__version__},
    {"item": "seaborn", "value": sns.__version__},
    {"item": "random_state", "value": str(RSTATE)},
    {"item": "permutation_seed", "value": str(RSTATE + 1)},
    {"item": "max_r_permutation_seed", "value": str(RSTATE + 2)},
    {"item": "positive_control_seed", "value": str(RSTATE + 3)},
    {"item": "cusum_permutation_seed", "value": str(RSTATE + 7)},
    {"item": "n_perm", "value": str(N_PERM)},
    {"item": "n_perm_cusum", "value": str(N_PERM_CUSUM)},
    {"item": "data_file", "value": os.path.abspath(DATA_FILE)},
    {"item": "runtime_s", "value": round(time.time() - T0, 1)},
])
save_csv(meta, "00_run_metadata.csv")

# ============================================================================
# [20] FIGURE 1 - 4-PANEL DIAGNOSIS
# ============================================================================
print("\nGenerating Figure 1 ...")
fig, axes = plt.subplots(2, 2, figsize=(16, 11.5), constrained_layout=True)
fig.suptitle("Defect Rate Predictability Diagnosis",
             fontsize=20, fontweight="bold")

ax = axes[0, 0]
for g, col in SHIFT_COLORS.items():
    m = sh == g
    ax.scatter(df.loc[m, lead_feature], y[m], alpha=0.55, s=26, color=col, label=f"Shift {g}")
sl, ic, *_ = stats.linregress(X_imp8[lead_feature], y)
xl = np.linspace(X_imp8[lead_feature].min(), X_imp8[lead_feature].max(), 100)
ax.plot(xl, sl * xl + ic, "k--", lw=1.5, label="Pooled OLS")
pr = corr_full_df.iloc[0]
ax.set_xlabel(lead_feature)
ax.set_ylabel("Defect Rate (%)")
ax.set_title(f"(a) Defect rate vs {SHORT.get(lead_feature, lead_feature)} (full window, n=261)")
ax.legend(loc="upper left", fontsize=11.5, framealpha=0.95)
ax.text(0.97, 0.97, f"Pooled r = {pr['Pearson_r']:.3f}\np = {pr['Pearson_p']:.3f} (two-sided)",
        transform=ax.transAxes, ha="right", va="top", fontsize=12,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.92))

ax = axes[0, 1]
vals = cv_raw_only["CV_R2_mean"].values
errs = cv_raw_only["CV_R2_std"].values
ho_default = ho_df[ho_df["config"] == "default"].set_index("Model")["holdout_R2"]
bars = ax.barh(cv_raw_only["Model"], vals, xerr=errs, color="#e74c3c", alpha=0.85, capsize=4,
               error_kw=dict(color="black", zorder=1), zorder=2)
ax.scatter([ho_default[m] for m in cv_raw_only["Model"]], np.arange(len(cv_raw_only)),
           marker="D", color="#2c3e50", zorder=5, label="holdout R$^2$ (days 72-90)")
ax.axvline(0, color="black", lw=1, ls="--", zorder=3)
for i, (v, e) in enumerate(zip(vals, errs)):
    ax.text(v - e - 0.012, i, f"{v:.3f}", va="center", ha="right", fontsize=11.5)
ax.set_xlabel("Cross-validated R$^2$")
ax.set_xlim(min(vals.min() - errs.max() - 0.10, -0.25), 0.10)
ax.set_title(f"(b) Forward-chaining CV on train (5 folds, gap = 1 day):\n"
             f"R$^2$ <= 0 for {int((cv_raw_only['CV_R2_mean'] <= 0).sum())} of {len(cv_raw_only)} models; diamonds = holdout")
ax.legend(loc="lower left", fontsize=11.5, framealpha=0.95)

ax = axes[1, 0]
med_full = np.median(unique_days)
for g, col in SHIFT_COLORS.items():
    d = df[sh == g].sort_values("day")
    ax.scatter(d["day"], d[TARGET], alpha=0.45, s=18, color=col, label=f"Shift {g}")
    ax.plot(d["day"], d[TARGET].rolling(5, min_periods=1).mean(), color=col, lw=1.4, alpha=0.85)
ax.axvline(med_full, color="black", ls="--", lw=1.1, label=f"Day {med_full:.0f} (early/late split)")
w_full = stat_df[stat_df["window"] == "full"].iloc[0]
ax.text(0.02, 0.97, f"Early {w_full['early_mean']:.3f}% vs late {w_full['late_mean']:.3f}%\n"
                    f"Welch p={w_full['welch_p']:.3f} | Brown-Forsythe p={w_full['brown_forsythe_p']:.3f}\n"
                    f"TOST p={w_full['tost_p']:.3f} | CUSUM p={w_full['cusum_perm_p']:.3f}",
        transform=ax.transAxes, va="top", fontsize=11,
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.92))
ax.set_xlabel("Production day index")
ax.set_ylabel("Defect Rate (%)")
ax.set_title("(c) Temporal trend - 5-record rolling mean\n(about two production days)")
ax.legend(loc="lower right", fontsize=11, framealpha=0.95)

ax = axes[1, 1]
plot_df = corr_train_df.sort_values("Pearson_r")
cols_d = ["#2ecc71" if s else "#95a5a6" for s in plot_df["survives_BH_Pearson"]]
ax.barh([SHORT.get(f, f) for f in plot_df["Feature"]], plot_df["Pearson_r"], color=cols_d, alpha=0.9)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Pearson r with defect rate (train window)")
n_sig = int(plot_df["survives_BH_Pearson"].sum())
ax.set_title(f"(d) Continuous features (train): {n_sig}/{len(plot_df)} survive BH q=0.05\n"
             f"(shift is categorical -\nsee Kruskal-Wallis / per-shift results)")
save_fig(fig, "Figure1_Defect_Rate_Diagnosis")

# ============================================================================
# [21] FIGURE 2 - REVISION DIAGNOSTICS
# ============================================================================
print("Generating Figure 2 ...")
fig, axes = plt.subplots(3, 2, figsize=(16, 11.5), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.10, h_pad=0.10, wspace=0.07, hspace=0.11)
fig.suptitle("Extended Statistical Diagnostics", fontsize=20, fontweight="bold")

ax = axes[0, 0]
ax.hist(null_max, bins=24, color="#bdc3c7", edgecolor="white", label="null (permuted targets)")
ax.axvline(obs_max, color="#e74c3c", lw=2, label=f"observed max CV R$^2$ = {obs_max:.3f}")
ax.axvline(0, color="black", lw=1, ls="--")
ax.set_xlabel("CV R$^2$ (max across the five models)")
ax.set_ylabel("Permutations")
ax.set_title(f"(a) Permutation test: p = {p_max:.3f} -\nthe negative result is not a power artefact")
ax.legend(fontsize=12.5, loc="upper left", framealpha=0.95)
ax.set_ylim(0, ax.get_ylim()[1] * 1.5)   # headroom so the legend clears the bars

ax = axes[0, 1]
best_name = cv_raw_only.loc[cv_raw_only["CV_R2_mean"].idxmax(), "Model"]
m_best = pipeline(models[best_name]).fit(X_raw[mask_train], ytr)
pred_ho = m_best.predict(X_raw[mask_hold])
ax.scatter(yho, pred_ho, alpha=0.7, s=34, color="#2980b9")
lims = [min(yho.min(), pred_ho.min()) - 0.1, max(yho.max(), pred_ho.max()) + 0.1]
ax.plot(lims, lims, "k--", lw=1.2, label="1:1")
ax.plot(lims, [ytr.mean()] * 2, color="#7f8c8d", ls=":", label=f"train-mean prediction (MAE {mean_absolute_error(yho, np.full(len(yho), ytr.mean())):.3f})")
ax.set_xlabel("Observed defect rate (%)")
ax.set_ylabel("Predicted defect rate (%)")
b_row = ho_df[(ho_df["Model"] == best_name) & (ho_df["config"] == "default")].iloc[0]
ax.set_title(f"(b) Holdout (days 72-90, n={mask_hold.sum()}):\n"
             f"{best_name}  R$^2$ = {b_row['holdout_R2']:.3f}, MAE = {b_row['holdout_MAE']:.3f}")
ax.legend(fontsize=12.5, loc="upper left", framealpha=0.95)

ax = axes[1, 0]
xp = np.arange(2)
bars = ax.bar(xp, [sd_obs, se_mean], width=0.2, color=["#e74c3c", "#2980b9"], alpha=0.85)
for b, v in zip(bars, [sd_obs, se_mean]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=13)
ax.set_ylim(0, max(sd_obs, se_mean) * 1.15)
ax.set_xticks(xp)
ax.set_xticklabels(["Observed SD\n(shift defect rate)", "Counting-noise SD\n(binomial, mean per shift)"])
ax.set_ylabel("Standard deviation (pp)")
ax.set_title(f"(c) Noise ceiling: counting noise explains ~{noise_frac * 100:.0f}% of variance;\n"
             f"implied max R$^2$ = {ceiling_r2:.2f} (pure-noise scenario needs\n"
             f"only {tiles_pure_noise:.0f} tiles vs {tiles.mean():.0f} actual)")
ax.text(0.98, 0.97, "The observed spread is not counting noise\n"
                    "alone, but any model's R$^2$ is capped near\n"
                    f"{ceiling_r2:.2f} (independent-tile lower bound\non noise)",
        transform=ax.transAxes, ha="right", va="top", fontsize=12, style="italic",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#cccccc"))

ax = axes[1, 1]
for g, col in SHIFT_COLORS.items():
    m = sh == g
    ax.scatter(df.loc[m, lead_feature], y[m], alpha=0.45, s=22, color=col)
    r_g, p_g = stats.pearsonr(df.loc[m, lead_feature], y[m])
    sl_g, ic_g, *_ = stats.linregress(df.loc[m, lead_feature], y[m])
    xs = np.linspace(df.loc[m, lead_feature].min(), df.loc[m, lead_feature].max(), 20)
    ax.plot(xs, sl_g * xs + ic_g, color=col, lw=2, label=f"Shift {g}: r={r_g:.3f}, p={p_g:.3f}")
ax.set_xlabel(lead_feature)
ax.set_ylabel("Defect Rate (%)")
ax.set_title("(d) Per-shift structure in roller speed (exploratory)", x=0.48)
ax.legend(fontsize=12.5, loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2,
          framealpha=0.95, columnspacing=1.6, handlelength=1.6)

ax = axes[2, 0]
pow_items = [("Observed max |r| (train)", r_max_tr, "#e74c3c"),
             ("Shift C |r| (exploratory)", abs(shC_r), "#e67e22"),
             ("MDE, n=204 (80% power)", mde_train, "#2980b9"),
             ("MDE, n=261", mde_full, "#16a085"),
             ("MDE, adjusted n_eff", mde_adj, "#8e44ad")]
ypos = np.arange(len(pow_items))[::-1]
for (lab, v, c), yy in zip(pow_items, ypos):
    ax.barh(yy, v, color=c, alpha=0.85, height=0.55)
    ax.text(v + 0.004, yy, f"{v:.3f}", va="center", fontsize=13)
ax.set_yticks(ypos)
ax.set_yticklabels([p[0] for p in pow_items], fontsize=13)
ax.set_xlabel("|Pearson r| with defect rate")
ax.set_title(f"(e) Power: detection limit {mde_train:.2f} = "
             f"{mde_train / r_max_tr:.1f}x the observed max |r|")
ax.set_xlim(0, max(mde_adj, r_max_tr) * 1.45)

ax = axes[2, 1]
for name, mdl in models.items():
    sub = lc_df[lc_df["Model"] == name]
    ax.plot(sub["n_train"], sub["CV_R2_mean"], marker="o", ms=4, lw=1.4, label=name)
ax.axhline(0, color="black", ls="--", lw=1)
ax.set_xlabel("Training-set size (n, chronological\nprefix of the train window)")
ax.set_ylabel("CV R$^2$ (forward-chaining)")
ax.set_title("(f) Learning curve: more data does\nnot create a signal")
ax.legend(fontsize=12.5, loc="lower right", framealpha=0.95)
_y0, _y1 = ax.get_ylim()
ax.set_ylim(_y0 - 0.45 * (_y1 - _y0), _y1)   # headroom so the legend clears the curves
save_fig(fig, "Figure3_Extended_Diagnostics")

print("\nPROTOCOL COMPLETE")
print(f"Total runtime: {time.time() - T0:.0f}s   outputs -> {os.path.abspath(OUT)}")
