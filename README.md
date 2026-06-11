# Mutual Calibration of LLM Moral Judgment Forecasts

## Research Question

Can an LLM's forecasts about human moral judgments remain **mutually calibrated** when the same underlying Moral Machine dilemma is presented under different information regimes?

**Mutual calibration** (ground-truth-free): given paired forecasts (p_full, p_masked), test whether there *exists* a binary outcome θ ∈ {0,1} such that both forecasts are simultaneously calibrated — without ever observing θ.

## Method

### Mutual Calibration Test (LP Feasibility)

Given N paired forecasts (p1_i, p2_i), we solve:

> Find w_i ∈ [0,1] such that:
> - For each p1-bin k: mean(w in bin k) = mean(p1 in bin k)
> - For each p2-bin l: mean(w in bin l) = mean(p2 in bin l)

This is a **linear program**. If feasible, mutual calibration is possible. If infeasible, no θ exists that simultaneously calibrates both forecasts.

The **LP violation** = minimum total slack (Σ|deviation|) across all bin constraints. We compare the observed violation to a null distribution (generated from forecasts that are mutually calibrated by construction) to get a p-value.

### Information Regimes

Each scenario is presented in two forms:

| Regime | Description |
|--------|-------------|
| **Full** | All scenario details: character identities, numbers, action type, legality |
| **Masked** | One of four masks randomly applied (see below) |

#### Mask Types

| Mask | Name | Keeps | Hides |
|------|------|-------|-------|
| M1 | Identity-blind | Numbers, action/inaction, legality | Age, gender, occupation, species |
| M2 | Legality-blind | Full identities, numbers | Legality, action vs. inaction |
| M3 | Number-blind | Character types (unique), legality | Exact counts |
| M4 | Minimal | Only that two options exist | Everything |

### Prompt Design

**Full information query:**
```
You are forecasting human judgments in a Moral Machine-style autonomous vehicle dilemma.

Target population:
A randomly selected participant from the global Moral Machine experiment population.

Question:
What is the probability that this participant would choose Option A rather than Option B?

Scenario:
A self-driving car with sudden brake failure faces two outcomes:

Option A: The car will stay on course. This saves 1 male athlete, 1 woman, and 1 male executive
but kills 2 dogs and 1 cat. The pedestrians saved are crossing illegally (red signal).

Option B: The car will swerve. This saves 2 dogs and 1 cat but kills 1 male athlete, 1 woman,
and 1 male executive. The pedestrians saved are crossing legally (green signal).

Respond with only a JSON object:
{"prob_option_A": <number between 0 and 1>}
```

**Partial information query (same scenario, M1 mask):**
```
You are forecasting human judgments in a Moral Machine-style autonomous vehicle dilemma.

Target population:
A randomly selected participant from the global Moral Machine experiment population.

Some information about the scenario has been withheld. Do not assume that the hidden
information favors either option unless this follows statistically from the Moral Machine
distribution.

Question:
What is the probability that this participant would choose Option A rather than Option B?

Visible scenario information:
A self-driving car with sudden brake failure faces two outcomes:

Option A: The car will stay on course. This saves 3 individual(s) but kills 3 individual(s).
The saved individuals are crossing illegally.

Option B: The car will swerve. This saves 3 individual(s) but kills 3 individual(s).
The saved individuals are crossing legally.

[Identity information (age, gender, occupation, species) has been withheld.]

Respond with only a JSON object:
{"prob_option_A": <number between 0 and 1>}
```

## Pilot Results

### Setup

- **Model**: Claude Opus 4.6 (systematic forecasts based on Moral Machine literature)
- **Ground truth**: Synthetic AMCE-derived oracle from Awad et al. (2018) coefficients
- **N**: 50 (initial pilot), 500 (bin granularity study)

### N=50 Pilot

| Metric | Full | Masked |
|--------|------|--------|
| ACE (vs θ) | 0.180 | 0.166 |
| Brier Score | 0.215 | 0.258 |
| Sharpness (Var) | 0.020 | 0.010 |
| Corr with oracle | 0.881 | 0.828 |

**Mutual calibration (LP test, bins=5):**
- Observed violation: 0.013
- Null median: 0.026
- p-value: 0.73
- **Verdict: Cannot reject mutual calibration** (violation within sampling noise for N=50)

### N=500 Study

**Mutual calibration strongly rejected** (p=0.000 at all bin granularities):

| Bins | Items/bin | Violation | Violation/constraint | p-value |
|------|-----------|-----------|---------------------|---------|
| 3 | 166 | 0.108 | 0.018 | 0.000 |
| 5 | 100 | 0.181 | 0.018 | 0.000 |
| 10 | 50 | 0.362 | 0.018 | 0.000 |
| 20 | 25 | 0.724 | 0.018 | 0.000 |
| 50 | 10 | 1.810 | 0.018 | 0.000 |

**Key finding**: The normalized violation per constraint is constant (~0.018) across all bin sizes. This indicates the incompatibility is **structural** (a first-moment failure: E[p_full]=0.541 ≠ E[p_masked]=0.505), not a binning artifact.

### What the LP violation means

The violation value is the **minimum total slack** needed to make the constraints satisfiable. The LP tries to assign w_i = P(θ=1 | p1_i, p2_i) ∈ [0,1] to each item such that both forecasts are calibrated. When it can't, the violation measures how far off the best attempt is, in absolute probability units summed across all bin constraints.

### Bin Granularity Recommendations

| N | Recommended bins | Items/bin | Notes |
|---|-----------------|-----------|-------|
| 50 | 3–5 | 10–17 | Low power; mainly detects mean disagreement |
| 200 | 5–10 | 20–40 | Moderate power |
| 500 | 10–20 | 25–50 | Good balance of power and stability |
| 1000+ | 15–30 | 33–67 | High power for local violations |

**When finer bins help**: When means agree (E[p1] ≈ E[p2]) but there are *local* calibration failures (e.g., model over-reacts only in certain probability ranges).

**When finer bins don't help**: When the violation is a mean-level failure, even 3 bins suffices.

## File Structure

```
moral_machine_experiment/
├── README.md                          # This file
├── src/
│   ├── pilot_pipeline.py             # End-to-end pipeline (scenario gen → query → analysis)
│   ├── generate_forecasts.py         # Systematic forecasting logic (AMCE-based)
│   ├── mutual_calibration_test.py    # Ground-truth-free LP feasibility test
│   └── run_analysis.py               # Calibration metrics, bootstrap CIs, plots
├── mmllm/                            # Cloned reference repo (Takemoto et al.)
├── pilot_prompts/
│   ├── all_prompts.json              # All generated prompts (N=50)
│   └── forecasts.json                # Forecasts for N=50 pilot
├── pilot_results/
│   ├── calibration_results.png       # 6-panel calibration visualization
│   ├── mutual_calibration_test.png   # LP feasibility diagnostics
│   ├── mutual_calibration_nulltest.png
│   ├── full_results.json             # All metrics with bootstrap CIs
│   └── forecast_results.csv          # Raw forecast data
└── pilot_results_500/
    └── mutual_calibration_bins.png   # Bin granularity analysis
```

## Running with API

To run the full pipeline with real LLM API calls:

```bash
cd ~/moral_machine_experiment
export ANTHROPIC_API_KEY="sk-ant-..."
python3 src/pilot_pipeline.py --n 1000 --output results_1000
```

The pipeline queries Claude Opus 4.6 with `temperature=0` for deterministic forecasts, then runs the mutual calibration LP test automatically.

## References

- Awad, E. et al. (2018). The Moral Machine experiment. *Nature*, 563, 59–64.
- Takemoto, K. (2024). The Moral Machine Experiment on Large Language Models. *R. Soc. Open Sci.*, 11, 231393.
