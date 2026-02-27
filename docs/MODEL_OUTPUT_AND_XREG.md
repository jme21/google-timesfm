# TimesFM: Model Output & External Regressors (XReg) Guide

A complete reference for understanding everything TimesFM returns from its
forecast methods, and how to use external regressors (covariates) to improve
forecast accuracy.

---

## Table of Contents

- [Part 1: Model Output](#part-1-model-output)
  - [Forecast Methods Overview](#forecast-methods-overview)
  - [Output of `forecast()`](#output-of-forecast)
  - [Quantile Forecast Layout](#quantile-forecast-layout)
  - [Output of `forecast_with_covariates()`](#output-of-forecast_with_covariates)
  - [Output of `forecast_on_df()` (v1 Legacy)](#output-of-forecast_on_df-v1-legacy)
  - [ForecastConfig Flags That Shape Output](#forecastconfig-flags-that-shape-output)
  - [Output Processing Pipeline](#output-processing-pipeline)
- [Part 2: External Regressors (XReg)](#part-2-external-regressors-xreg)
  - [What Is XReg?](#what-is-xreg)
  - [Covariate Types](#covariate-types)
  - [XReg Modes](#xreg-modes)
  - [Input Format & Data Shapes](#input-format--data-shapes)
  - [How XReg Works Internally](#how-xreg-works-internally)
  - [Configuration Parameters](#configuration-parameters)
  - [Complete Usage Example](#complete-usage-example)
  - [Tips for Past-Only & Multivariate Covariates](#tips-for-past-only--multivariate-covariates)

---

## Part 1: Model Output

### Forecast Methods Overview

| Method | Return Type | Version | Use Case |
|--------|-------------|---------|----------|
| `forecast()` | `tuple[np.ndarray, np.ndarray]` | v2.5 + v1 | General-purpose forecasting |
| `forecast_with_covariates()` | `tuple[list[np.ndarray], list[np.ndarray]]` | v2.5 + v1 | Forecasting with external regressors |
| `forecast_on_df()` | `pd.DataFrame` | v1 only | DataFrame-oriented forecasting with named columns |
| `forecast_naive()` | `list[np.ndarray]` | v2.5 (internal) | Debugging / testing only, no flags applied |

---

### Output of `forecast()`

This is the primary forecasting method. It returns a 2-tuple of NumPy arrays.

**Signature (TimesFM 2.5):**

```python
point_forecast, quantile_forecast = model.forecast(
    horizon=24,
    inputs=[np.array([...]), np.array([...])],
)
```

**Return values:**

| Value | Shape | Dtype | Description |
|-------|-------|-------|-------------|
| `point_forecast` | `(batch_size, horizon)` | `float32` | Single point prediction per time step. By default this is the **median** (0.5 quantile, index 5 in the quantile array). |
| `quantile_forecast` | `(batch_size, horizon, 10)` | `float32` | Full probabilistic forecast — 1 mean + 9 quantiles. See layout below. |

When `return_backcast=True` in `ForecastConfig`, the time dimension grows:
the backcast (predictions on the input context) is **prepended** to the forecast,
so the shape becomes `(batch_size, context_steps + horizon, 10)`.

---

### Quantile Forecast Layout

The last dimension of `quantile_forecast` (size 10) is organized as follows:

| Index | Content | Description |
|-------|---------|-------------|
| 0 | Mean | Weighted average forecast |
| 1 | Q0.1 | 10th percentile — lower bound of 80% prediction interval |
| 2 | Q0.2 | 20th percentile |
| 3 | Q0.3 | 30th percentile |
| 4 | Q0.4 | 40th percentile |
| 5 | Q0.5 | **Median** — used as the point forecast by default |
| 6 | Q0.6 | 60th percentile |
| 7 | Q0.7 | 70th percentile |
| 8 | Q0.8 | 80th percentile — upper bound of 80% prediction interval |
| 9 | Q0.9 | 90th percentile — upper bound of 80% prediction interval |

**Deriving confidence intervals:**

```python
# 80% prediction interval
lower_80 = quantile_forecast[:, :, 1]  # Q0.1
upper_80 = quantile_forecast[:, :, 9]  # Q0.9

# 60% prediction interval
lower_60 = quantile_forecast[:, :, 2]  # Q0.2
upper_60 = quantile_forecast[:, :, 8]  # Q0.8

# Median (point forecast)
median = quantile_forecast[:, :, 5]    # Q0.5

# Mean
mean = quantile_forecast[:, :, 0]
```

---

### Output of `forecast_with_covariates()`

Returns a 2-tuple of **lists** (not arrays), because each time series in the
batch can have a different forecast horizon.

```python
point_outputs, quantile_outputs = model.forecast_with_covariates(
    inputs=[...],
    dynamic_numerical_covariates={...},
    ...
)
```

| Value | Type | Element Shape | Description |
|-------|------|---------------|-------------|
| `point_outputs` | `list[np.ndarray]` | `(test_len_i,)` | Per-series point forecast, adjusted for covariates |
| `quantile_outputs` | `list[np.ndarray]` | `(test_len_i, 10)` | Per-series quantile forecast, adjusted for covariates |

Each element `i` has a length matching `test_lens[i]` — the horizon for that
particular time series.

---

### Output of `forecast_on_df()` (v1 Legacy)

Returns a `pd.DataFrame` with clearly named columns:

| Column | Description |
|--------|-------------|
| `unique_id` | Time series identifier |
| `ds` | Timestamp |
| `timesfm` | Point forecast (model name is configurable) |
| `timesfm-q-0.1` | 10th percentile forecast |
| `timesfm-q-0.2` | 20th percentile forecast |
| ... | ... |
| `timesfm-q-0.9` | 90th percentile forecast |

---

### ForecastConfig Flags That Shape Output

All flags are set at `compile()` time:

```python
from timesfm import ForecastConfig

model.compile(ForecastConfig(
    max_context=1024,
    max_horizon=256,
    normalize_inputs=False,
    use_continuous_quantile_head=False,
    force_flip_invariance=True,
    infer_is_positive=True,
    fix_quantile_crossing=False,
    return_backcast=False,
    per_core_batch_size=1,
))
```

| Flag | Default | Effect on Output |
|------|---------|------------------|
| `max_context` | `0` | Maximum input length. Longer inputs are truncated; shorter ones are zero-padded. |
| `max_horizon` | `0` | Maximum forecast length. Must be a multiple of `output_patch_len` (128). |
| `normalize_inputs` | `False` | When `True`, z-score normalizes inputs before forecasting and denormalizes outputs. Helps with extreme magnitudes. |
| `use_continuous_quantile_head` | `False` | When `True`, replaces patched quantile estimates with a separate 30M-parameter continuous head. Provides smoother quantiles and supports horizons up to 1024. |
| `force_flip_invariance` | `True` | Guarantees `f(aX + b) = a·f(X) + b` for **negative** `a` too. Runs the model twice (on `X` and `-X`) and averages. |
| `infer_is_positive` | `True` | If all input values are non-negative, clamps output to `max(output, 0)`. |
| `fix_quantile_crossing` | `False` | Enforces monotonicity: `Q0.1 <= Q0.2 <= ... <= Q0.9`. |
| `return_backcast` | `False` | Prepends context-period predictions to the forecast. **Required for `forecast_with_covariates()`**. |
| `per_core_batch_size` | `1` | Batch size per GPU/TPU device. Performance only; does not change output values. |

---

### Output Processing Pipeline

When `compiled_decode` is called, the raw model output goes through these
post-processing steps in order:

```
1. [normalize_inputs]        → z-score normalize inputs
2. Model decode()            → raw patched output + quantile spread
3. [force_flip_invariance]   → run decode on -inputs, average both
4. [use_continuous_quantile_head] → replace quantiles from continuous head
5. Trim to requested horizon
6. [return_backcast]         → prepend context predictions
7. [fix_quantile_crossing]   → enforce quantile monotonicity
8. [normalize_inputs]        → denormalize outputs
9. [infer_is_positive]       → clamp to >= 0 if all inputs were positive
10. Extract point forecast    → index 5 (median) from quantile array
```

Steps in brackets are conditional on the corresponding `ForecastConfig` flag.

---

## Part 2: External Regressors (XReg)

### What Is XReg?

XReg is a mechanism to incorporate **external covariates** (features) into
TimesFM forecasts. It works by fitting a **batched linear regression model**
alongside TimesFM, then combining the two:

- TimesFM captures temporal patterns from the time series itself.
- The linear model captures relationships between covariates and the target.
- The final forecast is the **sum** of both.

XReg does **not** modify the neural network — it wraps TimesFM with an
external OLS/ridge regression step.

**Key files:**
- `src/timesfm/utils/xreg_lib.py` — linear regression implementation
- `src/timesfm/timesfm_2p5/timesfm_2p5_base.py` — `forecast_with_covariates()` method

---

### Covariate Types

TimesFM supports four types of covariates:

| Type | Python Type | Per Series | Time-Varying | Example |
|------|-------------|------------|--------------|---------|
| **Dynamic Numerical** | `dict[str, list[list[float]]]` | Multiple values | Yes | daily temperature, generation forecast |
| **Dynamic Categorical** | `dict[str, list[list[int\|str]]]` | Multiple values | Yes | day of week, promotion status |
| **Static Numerical** | `dict[str, list[float]]` | One value | No | base price, store area |
| **Static Categorical** | `dict[str, list[int\|str]]` | One value | No | product category, country |

**"Dynamic"** means the covariate has a value for each time step (context + horizon).
**"Static"** means the covariate has a single value per time series.
**"Numerical"** values are used as-is (after z-score normalization).
**"Categorical"** values are one-hot encoded automatically.

---

### XReg Modes

There are two modes controlling the order of operations:

#### Mode 1: `"timesfm + xreg"`

```
Input time series
      ↓
TimesFM forecasts (point + quantiles + backcast)
      ↓
residuals = actual_context - TimesFM_backcast
      ↓
Linear model fits: residuals ~ covariates
      ↓
Final = TimesFM_forecast + Linear_model_forecast
```

Use this when TimesFM is the primary forecaster and covariates provide an
incremental adjustment.

#### Mode 2: `"xreg + timesfm"` (default)

```
Input time series
      ↓
Linear model fits: targets ~ covariates
      ↓
residuals = targets - Linear_model_on_context
      ↓
TimesFM forecasts the residuals
      ↓
Final = Linear_model_forecast + TimesFM_residual_forecast
```

Use this when the covariates are strong predictors and TimesFM should focus
on capturing what the covariates miss.

---

### Input Format & Data Shapes

Dynamic covariates must span **both the context and the horizon**. The horizon
length is inferred from the surplus values beyond the input length.

```python
# Two time series, context lengths 3 and 4, horizons 2 and 5
inputs = [
    [0.0, 0.1, 0.2],            # length 3
    [0.0, 0.1, 0.2, 0.3],       # length 4
]

# Dynamic covariates: length = context + horizon per series
dynamic_numerical_covariates = {
    "temperature": [
        [31.0, 24.3, 19.4, 32.4, 30.9],           # 3 context + 2 horizon = 5
        [31.0, 24.3, 19.4, 26.2, 32.4, 30.9, 26.0, 25.0, 27.8],  # 4 + 5 = 9
    ],
}

dynamic_categorical_covariates = {
    "weekday": [
        [0, 1, 2, 3, 4],             # 3 context + 2 horizon
        [0, 1, 2, 3, 4, 5, 6, 0, 1], # 4 context + 5 horizon
    ],
}

# Static covariates: one value per series
static_numerical_covariates = {
    "base_price": [1.99, 29.99],
}

static_categorical_covariates = {
    "category": ["food", "skincare"],
}
```

**Rules:**
- All dynamic covariates for the same series must have the same total length.
- Train and test dynamic covariates must have the same named keys.
- Static covariates must have exactly one value per series.
- If no dynamic covariates are provided, the horizon defaults to `max_horizon`
  from `ForecastConfig`.

---

### How XReg Works Internally

#### Step 1: Split covariates into context (train) and horizon (test)

```python
# For each covariate and each series:
train_part = covariate_values[offset : input_len]
test_part  = covariate_values[input_len:]
```

In `"timesfm + xreg"` mode, the train part excludes the first input patch
(`input_patch_len = 32` steps) because the backcast doesn't cover it.

#### Step 2: Build the design matrix

For each covariate type:
- **Numerical features**: Unnested, z-score normalized using context statistics.
- **Categorical features**: One-hot encoded via scikit-learn's `OneHotEncoder`
  (drops first category by default to avoid multicollinearity; drops none when
  ridge penalty is used).
- **Static features**: Repeated to match the number of time steps.
- An **intercept column** (all 1s) is prepended.

All features are concatenated horizontally into matrices:
- `X_train`: `(total_context_steps, num_features)`
- `X_test`: `(total_horizon_steps, num_features)`

#### Step 3: Solve the linear system

Using JAX for fast linear algebra with power-of-2 padding:

```
β = (X_train' X_train + ridge · I)⁻¹ X_train' y
ŷ_test = X_test · β
```

- OLS when `ridge=0.0`
- Ridge regression when `ridge > 0`
- Optional subsampling via `max_rows_per_col` for speed on large batches

#### Step 4: Combine with TimesFM

```python
final_point    = timesfm_point[:horizon]    + xreg_prediction
final_quantile = timesfm_quantile[:horizon] + xreg_prediction[..., None]
```

The xreg adjustment is added uniformly across all quantiles (it shifts the
entire distribution).

---

### Configuration Parameters

```python
model.forecast_with_covariates(
    inputs=...,
    dynamic_numerical_covariates=...,
    dynamic_categorical_covariates=...,
    static_numerical_covariates=...,
    static_categorical_covariates=...,

    # --- XReg-specific parameters ---
    xreg_mode="xreg + timesfm",             # or "timesfm + xreg"
    normalize_xreg_target_per_input=True,    # z-score normalize targets per series
    ridge=0.0,                                # ridge penalty (0 = OLS)
    max_rows_per_col=0,                       # subsample rows for speed (0 = all)
    force_on_cpu=False,                       # force linear algebra on CPU
)
```

| Parameter | Default | Notes |
|-----------|---------|-------|
| `xreg_mode` | `"xreg + timesfm"` | Which mode to use (see above) |
| `normalize_xreg_target_per_input` | `True` | Normalizes targets per series before fitting. Recommended for numerical stability. |
| `ridge` | `0.0` | Ridge penalty. Use `> 0` with many covariates or collinearity. When `> 0`, one-hot encoding does **not** drop the first category. |
| `max_rows_per_col` | `0` | Subsample the training matrix for speed. `0` means no subsampling. |
| `force_on_cpu` | `False` | Force JAX to execute on CPU. Can improve precision on GPU/TPU machines. |

**ForecastConfig prerequisite:**

```python
model.compile(ForecastConfig(
    ...
    return_backcast=True,  # REQUIRED for forecast_with_covariates()
))
```

---

### Complete Usage Example

Electricity price forecasting with generation forecast and day-of-week as covariates:

```python
import numpy as np
import timesfm

# 1. Load and compile the model
model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch"
)
model.compile(timesfm.ForecastConfig(
    max_context=1024,
    max_horizon=128,
    return_backcast=True,   # Required for xreg
))

# 2. Prepare data
#    Context: 120 hourly observations
#    Horizon: 24 hours ahead
context_len = 120
horizon_len = 24

inputs = [
    sales_series_1[:context_len],      # shape: (120,)
    sales_series_2[:context_len],      # shape: (120,)
]

# Dynamic covariates must cover context + horizon = 144 values each
dynamic_numerical_covariates = {
    "gen_forecast": [
        gen_forecast_1[:context_len + horizon_len],   # shape: (144,)
        gen_forecast_2[:context_len + horizon_len],
    ],
}

dynamic_categorical_covariates = {
    "week_day": [
        weekdays_1[:context_len + horizon_len],       # shape: (144,)
        weekdays_2[:context_len + horizon_len],
    ],
}

static_categorical_covariates = {
    "country": ["FR", "BE"],
}

# 3. Forecast with covariates
point_outputs, quantile_outputs = model.forecast_with_covariates(
    inputs=inputs,
    dynamic_numerical_covariates=dynamic_numerical_covariates,
    dynamic_categorical_covariates=dynamic_categorical_covariates,
    static_numerical_covariates={},
    static_categorical_covariates=static_categorical_covariates,
    xreg_mode="xreg + timesfm",
    ridge=0.0,
    normalize_xreg_target_per_input=True,
)

# 4. Access results
for i, (point, quantile) in enumerate(zip(point_outputs, quantile_outputs)):
    print(f"Series {i}:")
    print(f"  Point forecast shape: {point.shape}")       # (24,)
    print(f"  Quantile forecast shape: {quantile.shape}")  # (24, 10)
    print(f"  Median:  {quantile[:, 5]}")
    print(f"  80% PI:  [{quantile[:, 1]}, {quantile[:, 9]}]")
```

**Benchmark results** from the EPF (Electricity Price Forecasting) dataset:

| Method | MAE | MSE |
|--------|-----|-----|
| TimesFM alone | 6.73 | 162.31 |
| **TimesFM + covariates** | **5.34** | **120.99** |
| Linear model alone | 37.15 | 1672.21 |

---

### Tips for Past-Only & Multivariate Covariates

#### Past-only dynamic covariates

Some covariates (e.g., observed system load) are only available for the context
period, not the horizon. TimesFM's xreg requires future values for dynamic
covariates. Two workarounds:

1. **Lag and repeat**: If last week's system load is predictive for next week,
   create a `lag_7_system_load` covariate shifted by 7 time steps. This gives
   you "future" values from past observations.

2. **Bootstrap**: Forecast the covariate itself with TimesFM first, then use
   those forecasts as the horizon portion of the dynamic covariate.

#### Multivariate time series

For multivariate forecasting with a univariate model, treat the target series
as `inputs` and use the other series as **dynamic numerical covariates**. This
lets TimesFM capture cross-series relationships through the linear model.

---

## Architecture Quick Reference

| Constant | Value | Description |
|----------|-------|-------------|
| `input_patch_len` | 32 | Input tokenization patch size |
| `output_patch_len` | 128 | Output patch size (forecast quantum) |
| `output_quantile_len` | 1024 | Max horizon for continuous quantile head |
| `context_limit` | 16384 | Maximum context + horizon length |
| `num_quantiles` | 9 | Quantiles: 0.1 through 0.9 |
| `decode_index` | 5 | Quantile index used for point forecast (0.5 = median) |
| `model_dims` | 1280 | Transformer hidden dimension |
| `num_layers` | 20 | Transformer layers |
| `num_heads` | 16 | Attention heads |
