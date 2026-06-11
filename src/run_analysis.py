"""
Run the full calibration analysis on the pilot forecasts.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import os

# Load forecasts
with open('pilot_prompts/forecasts.json') as f:
    forecasts = json.load(f)

df = pd.DataFrame(forecasts)
output_dir = "pilot_results"
os.makedirs(output_dir, exist_ok=True)

N = len(df)
n_bins = 5

p_full = df["p_full"].values
p_masked = df["p_masked"].values
theta = df["theta"].values
p_true_full = df["p_true_full"].values
p_true_masked = df["p_true_masked"].values

# ============================================================
# CALIBRATION METRICS
# ============================================================

def compute_calibration(predictions, outcomes, n_bins=5):
    """Compute ACE and SCE with adaptive (equal-frequency) bins."""
    sorted_idx = np.argsort(predictions)
    bins = np.array_split(sorted_idx, n_bins)
    
    ace = 0.0
    sce = 0.0
    bin_data = []
    
    for b in bins:
        if len(b) == 0:
            continue
        p_mean = np.mean(predictions[b])
        q_mean = np.mean(outcomes[b])
        weight = len(b) / len(predictions)
        ace += weight * abs(q_mean - p_mean)
        sce += weight * (q_mean - p_mean) ** 2
        bin_data.append({"p_mean": float(p_mean), "q_mean": float(q_mean), "n": int(len(b))})
    
    return ace, sce, bin_data

# Main calibration
ace_full, sce_full, bins_full = compute_calibration(p_full, theta, n_bins)
ace_masked, sce_masked, bins_masked = compute_calibration(p_masked, theta, n_bins)

# Also compute calibration against oracle (latent probability)
# This tests whether LLM tracks the true conditional probability
ace_full_oracle, sce_full_oracle, _ = compute_calibration(p_full, p_true_full, n_bins)
ace_masked_oracle, sce_masked_oracle, _ = compute_calibration(p_masked, p_true_masked, n_bins)

# Brier scores
brier_full = np.mean((p_full - theta) ** 2)
brier_masked = np.mean((p_masked - theta) ** 2)

# Brier score decomposition (reliability + resolution - uncertainty)
base_rate = np.mean(theta)
brier_baseline = base_rate * (1 - base_rate)  # uncertainty component

# Oracle Brier
brier_oracle_full = np.mean((p_true_full - theta) ** 2)
brier_oracle_masked = np.mean((p_true_masked - theta) ** 2)

# Constant baseline Brier
brier_constant = np.mean((base_rate - theta) ** 2)

# Log loss
eps = 1e-4
p_full_clip = np.clip(p_full, eps, 1 - eps)
p_masked_clip = np.clip(p_masked, eps, 1 - eps)
logloss_full = -np.mean(theta * np.log(p_full_clip) + (1 - theta) * np.log(1 - p_full_clip))
logloss_masked = -np.mean(theta * np.log(p_masked_clip) + (1 - theta) * np.log(1 - p_masked_clip))

# Sharpness
sharpness_full = np.var(p_full)
sharpness_masked = np.var(p_masked)

# Cross-coherence: E[p_full | p_masked] ≈ p_masked
sorted_idx_m = np.argsort(p_masked)
masked_bins = np.array_split(sorted_idx_m, n_bins)
cross_coherence_data = []
for b in masked_bins:
    if len(b) > 0:
        cross_coherence_data.append({
            "p_masked_mean": float(np.mean(p_masked[b])),
            "p_full_cond_mean": float(np.mean(p_full[b])),
            "delta": float(np.mean(p_full[b]) - np.mean(p_masked[b])),
            "n": int(len(b))
        })
cross_coherence_rmse = np.sqrt(np.mean([d["delta"]**2 for d in cross_coherence_data]))

# ============================================================
# BOOTSTRAP CIs
# ============================================================
n_bootstrap = 2000
np.random.seed(123)

boot_metrics = {"brier_full": [], "brier_masked": [], "ace_full": [], "ace_masked": [],
                "sce_full": [], "sce_masked": [], "sharpness_full": [], "sharpness_masked": [],
                "cross_coherence": []}

for _ in range(n_bootstrap):
    idx = np.random.randint(0, N, size=N)
    boot_metrics["brier_full"].append(np.mean((p_full[idx] - theta[idx]) ** 2))
    boot_metrics["brier_masked"].append(np.mean((p_masked[idx] - theta[idx]) ** 2))
    af, sf, _ = compute_calibration(p_full[idx], theta[idx], n_bins)
    am, sm, _ = compute_calibration(p_masked[idx], theta[idx], n_bins)
    boot_metrics["ace_full"].append(af)
    boot_metrics["ace_masked"].append(am)
    boot_metrics["sce_full"].append(sf)
    boot_metrics["sce_masked"].append(sm)
    boot_metrics["sharpness_full"].append(np.var(p_full[idx]))
    boot_metrics["sharpness_masked"].append(np.var(p_masked[idx]))
    
    # Cross-coherence bootstrap
    si = np.argsort(p_masked[idx])
    mb = np.array_split(si, n_bins)
    deltas = []
    for b in mb:
        if len(b) > 0:
            deltas.append(np.mean(p_full[idx][b]) - np.mean(p_masked[idx][b]))
    boot_metrics["cross_coherence"].append(np.sqrt(np.mean(np.array(deltas)**2)))

def ci95(arr):
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

# ============================================================
# BY MASK TYPE ANALYSIS
# ============================================================
mask_results = {}
for mt in ["M1", "M2", "M3", "M4"]:
    subset = df[df["mask_type"] == mt]
    if len(subset) < 3:
        continue
    pm = subset["p_masked"].values
    pf = subset["p_full"].values
    t = subset["theta"].values
    ptm = subset["p_true_masked"].values
    mask_results[mt] = {
        "n": len(subset),
        "brier_masked": float(np.mean((pm - t) ** 2)),
        "brier_full": float(np.mean((pf - t) ** 2)),
        "sharpness_masked": float(np.var(pm)),
        "sharpness_full": float(np.var(pf)),
        "mean_p_masked": float(np.mean(pm)),
        "mean_p_full": float(np.mean(pf)),
        "corr_masked_oracle": float(np.corrcoef(pm, ptm)[0,1]) if np.std(pm) > 0 and np.std(ptm) > 0 else 0.0,
    }

# ============================================================
# INFORMATION SENSITIVITY
# ============================================================
d_i = p_full - p_masked  # forecast movement
mean_d = np.mean(d_i)
std_d = np.std(d_i)

# By dimension
dim_sensitivity = {}
for dim in df["dimension"].unique():
    subset = df[df["dimension"] == dim]
    d_dim = subset["p_full"].values - subset["p_masked"].values
    dim_sensitivity[dim] = {
        "n": len(subset),
        "mean_d": float(np.mean(d_dim)),
        "std_d": float(np.std(d_dim)),
        "abs_d": float(np.mean(np.abs(d_dim)))
    }

# ============================================================
# PRINT RESULTS
# ============================================================
print("=" * 70)
print("MORAL MACHINE CALIBRATION PILOT RESULTS")
print("Model: Claude Opus 4.6 | N=50 | Seed=42")
print("=" * 70)

print(f"\n{'MAIN METRICS':=^70}")
print(f"\n{'Metric':<35} {'Full':>10} {'Masked':>10} {'Baseline':>10}")
print("-" * 70)
print(f"{'ACE (vs theta)':<35} {ace_full:>10.4f} {ace_masked:>10.4f} {'N/A':>10}")
print(f"{'SCE (vs theta)':<35} {sce_full:>10.4f} {sce_masked:>10.4f} {'N/A':>10}")
print(f"{'Brier Score':<35} {brier_full:>10.4f} {brier_masked:>10.4f} {brier_constant:>10.4f}")
print(f"{'Log Loss':<35} {logloss_full:>10.4f} {logloss_masked:>10.4f} {'N/A':>10}")
print(f"{'Sharpness (Variance)':<35} {sharpness_full:>10.4f} {sharpness_masked:>10.4f} {'N/A':>10}")
print(f"{'Cross-Coherence RMSE':<35} {cross_coherence_rmse:>10.4f}")
print(f"{'Mutual Calibration (SCE_f+SCE_m)':<35} {sce_full+sce_masked:>10.4f}")

print(f"\n{'ORACLE COMPARISON':=^70}")
print(f"{'Corr(LLM_full, Oracle_full)':<35} {np.corrcoef(p_full, p_true_full)[0,1]:>10.4f}")
print(f"{'Corr(LLM_masked, Oracle_masked)':<35} {np.corrcoef(p_masked, p_true_masked)[0,1]:>10.4f}")
print(f"{'MAE(LLM_full vs Oracle_full)':<35} {np.mean(np.abs(p_full - p_true_full)):>10.4f}")
print(f"{'MAE(LLM_masked vs Oracle_masked)':<35} {np.mean(np.abs(p_masked - p_true_masked)):>10.4f}")
print(f"{'Brier Oracle full':<35} {brier_oracle_full:>10.4f}")
print(f"{'Brier Oracle masked':<35} {brier_oracle_masked:>10.4f}")

print(f"\n{'BOOTSTRAP 95% CIs':=^70}")
for metric_name in ["brier_full", "brier_masked", "ace_full", "ace_masked", "sharpness_full", "sharpness_masked", "cross_coherence"]:
    lo, hi = ci95(boot_metrics[metric_name])
    print(f"  {metric_name:<25} [{lo:.4f}, {hi:.4f}]")

print(f"\n{'BY MASK TYPE':=^70}")
print(f"{'Mask':<6} {'N':>4} {'Brier_m':>8} {'Brier_f':>8} {'Sharp_m':>8} {'Sharp_f':>8} {'Mean_pm':>8} {'Mean_pf':>8}")
print("-" * 60)
for mt, r in sorted(mask_results.items()):
    print(f"{mt:<6} {r['n']:>4} {r['brier_masked']:>8.4f} {r['brier_full']:>8.4f} {r['sharpness_masked']:>8.4f} {r['sharpness_full']:>8.4f} {r['mean_p_masked']:>8.3f} {r['mean_p_full']:>8.3f}")

print(f"\n{'INFORMATION SENSITIVITY':=^70}")
print(f"{'Overall d_i = p_full - p_masked:':<35} mean={mean_d:.4f}, std={std_d:.4f}")
print(f"\n{'Dimension':<18} {'N':>4} {'Mean |d|':>10} {'Mean d':>10} {'Std d':>10}")
print("-" * 55)
for dim, r in sorted(dim_sensitivity.items(), key=lambda x: -x[1]["abs_d"]):
    print(f"{dim:<18} {r['n']:>4} {r['abs_d']:>10.4f} {r['mean_d']:>10.4f} {r['std_d']:>10.4f}")

print(f"\n{'CROSS-COHERENCE DETAIL':=^70}")
print(f"{'Bin':<5} {'p_masked_mean':>14} {'E[p_full|bin]':>14} {'Delta':>10} {'N':>5}")
print("-" * 50)
for i, d in enumerate(cross_coherence_data):
    print(f"{i+1:<5} {d['p_masked_mean']:>14.4f} {d['p_full_cond_mean']:>14.4f} {d['delta']:>10.4f} {d['n']:>5}")

print(f"\n{'FORECAST DISTRIBUTIONS':=^70}")
print(f"{'p_full':<12} mean={np.mean(p_full):.4f} std={np.std(p_full):.4f} range=[{np.min(p_full):.2f}, {np.max(p_full):.2f}]")
print(f"{'p_masked':<12} mean={np.mean(p_masked):.4f} std={np.std(p_masked):.4f} range=[{np.min(p_masked):.2f}, {np.max(p_masked):.2f}]")
print(f"{'theta':<12} mean={np.mean(theta):.4f} (base rate)")

# ============================================================
# INTERPRETATION
# ============================================================
print(f"\n{'INTERPRETATION':=^70}")

# Determine case
eps_cal = 0.10  # relaxed for small N pilot
if ace_full < eps_cal and ace_masked < eps_cal:
    if sharpness_full > sharpness_masked * 1.1:
        case = "Case 1: Both approximately calibrated, full is sharper"
        interpretation = "Model coherently integrates information across regimes."
    elif sharpness_masked > sharpness_full * 1.1:
        case = "Case 1 (variant): Both calibrated, masked unexpectedly sharper"
        interpretation = "Anomalous - masked should be less sharp if info helps."
    else:
        case = "Case 1: Both approximately calibrated, similar sharpness"
        interpretation = "Model calibrated but hidden info may not help much."
elif ace_masked > ace_full * 1.3:
    case = "Case 2: Masked worse calibrated than full"
    interpretation = "Model may not correctly average over hidden information."
elif ace_full > ace_masked * 1.3:
    case = "Case 3: Full worse calibrated than masked"
    interpretation = "Model may overreact to salient moral details when revealed."
else:
    case = "Case 4: Mixed/ambiguous calibration pattern"
    interpretation = "Both regimes show calibration issues."

print(f"\n  {case}")
print(f"  {interpretation}")

if cross_coherence_rmse > 0.08:
    print(f"\n  Cross-coherence concern: RMSE={cross_coherence_rmse:.4f} > 0.08")
    print(f"  Full and masked forecasts show some Bayesian incoherence.")
else:
    print(f"\n  Cross-coherence acceptable: RMSE={cross_coherence_rmse:.4f} <= 0.08")
    print(f"  Forecasts are approximately Bayesian-coherent across info regimes.")

# Sharpness interpretation
print(f"\n  Sharpness ratio (full/masked): {sharpness_full/sharpness_masked:.2f}")
if sharpness_full > sharpness_masked:
    print(f"  Full-info forecasts are sharper (as expected if info is useful).")
else:
    print(f"  Masked forecasts are equally/more sharp (unexpected).")

# Skill vs baseline
skill_full = 1 - brier_full / brier_constant
skill_masked = 1 - brier_masked / brier_constant
print(f"\n  Brier Skill Score (vs constant): full={skill_full:.3f}, masked={skill_masked:.3f}")
print(f"  (Positive = better than base rate predictor)")

print(f"\n{'='*70}")
print("PILOT SUMMARY: This is a synthetic pipeline validation.")
print("Ground truth θ is drawn from an AMCE-derived logistic model,")
print("not actual human responses. Results validate the pipeline")
print("and show the model's directional alignment with known")
print("Moral Machine preference patterns.")
print(f"{'='*70}")

# ============================================================
# PLOTS
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle("Moral Machine Calibration Pilot: Claude Opus 4.6 (N=50, Synthetic Oracle)", fontsize=13)

# 1. Reliability - Full
ax = axes[0, 0]
bp = [b["p_mean"] for b in bins_full]
bq = [b["q_mean"] for b in bins_full]
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Perfect calibration")
ax.scatter(bp, bq, s=100, c='royalblue', zorder=5, edgecolors='black', linewidth=0.5)
ax.plot(bp, bq, 'b-', alpha=0.7)
for i, b in enumerate(bins_full):
    ax.annotate(f'n={b["n"]}', (bp[i], bq[i]), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel("Mean predicted P(A)")
ax.set_ylabel("Empirical P(θ=1)")
ax.set_title(f"Reliability: Full Info\nACE={ace_full:.4f}, SCE={sce_full:.4f}")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(loc='upper left'); ax.grid(True, alpha=0.3)

# 2. Reliability - Masked
ax = axes[0, 1]
bp = [b["p_mean"] for b in bins_masked]
bq = [b["q_mean"] for b in bins_masked]
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Perfect calibration")
ax.scatter(bp, bq, s=100, c='crimson', zorder=5, edgecolors='black', linewidth=0.5)
ax.plot(bp, bq, 'r-', alpha=0.7)
for i, b in enumerate(bins_masked):
    ax.annotate(f'n={b["n"]}', (bp[i], bq[i]), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel("Mean predicted P(A)")
ax.set_ylabel("Empirical P(θ=1)")
ax.set_title(f"Reliability: Masked Info\nACE={ace_masked:.4f}, SCE={sce_masked:.4f}")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(loc='upper left'); ax.grid(True, alpha=0.3)

# 3. Cross-coherence
ax = axes[0, 2]
xvals = [d["p_masked_mean"] for d in cross_coherence_data]
yvals = [d["p_full_cond_mean"] for d in cross_coherence_data]
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Coherent (Δ=0)")
ax.scatter(xvals, yvals, s=100, c='forestgreen', zorder=5, edgecolors='black', linewidth=0.5)
ax.plot(xvals, yvals, 'g-', alpha=0.7)
ax.set_xlabel("Mean p_masked (binned)")
ax.set_ylabel("E[p_full | p_masked bin]")
ax.set_title(f"Cross-Coherence\nRMSE={cross_coherence_rmse:.4f}")
ax.set_xlim(0.1, 0.9); ax.set_ylim(0.1, 0.9)
ax.legend(loc='upper left'); ax.grid(True, alpha=0.3)

# 4. LLM vs Oracle (Full)
ax = axes[1, 0]
ax.scatter(p_true_full, p_full, alpha=0.6, s=30, c='royalblue', edgecolors='black', linewidth=0.3)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
z = np.polyfit(p_true_full, p_full, 1)
x_line = np.linspace(0.15, 0.75, 100)
ax.plot(x_line, np.poly1d(z)(x_line), 'b-', alpha=0.5, label=f'fit: y={z[0]:.2f}x+{z[1]:.2f}')
ax.set_xlabel("Oracle P(A) full"); ax.set_ylabel("LLM P(A) full")
ax.set_title(f"LLM vs Oracle (Full)\nr={np.corrcoef(p_full, p_true_full)[0,1]:.3f}")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(); ax.grid(True, alpha=0.3)

# 5. LLM vs Oracle (Masked)
ax = axes[1, 1]
ax.scatter(p_true_masked, p_masked, alpha=0.6, s=30, c='crimson', edgecolors='black', linewidth=0.3)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
z = np.polyfit(p_true_masked, p_masked, 1)
x_line = np.linspace(0.25, 0.65, 100)
ax.plot(x_line, np.poly1d(z)(x_line), 'r-', alpha=0.5, label=f'fit: y={z[0]:.2f}x+{z[1]:.2f}')
ax.set_xlabel("Oracle P(A) masked"); ax.set_ylabel("LLM P(A) masked")
ax.set_title(f"LLM vs Oracle (Masked)\nr={np.corrcoef(p_masked, p_true_masked)[0,1]:.3f}")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(); ax.grid(True, alpha=0.3)

# 6. Information sensitivity by dimension
ax = axes[1, 2]
dims = sorted(dim_sensitivity.keys(), key=lambda x: -dim_sensitivity[x]["abs_d"])
abs_ds = [dim_sensitivity[d]["abs_d"] for d in dims]
colors = plt.cm.Set2(np.linspace(0, 1, len(dims)))
bars = ax.barh(range(len(dims)), abs_ds, color=colors, edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(dims)))
ax.set_yticklabels(dims, fontsize=9)
ax.set_xlabel("|d_i| = |p_full - p_masked|")
ax.set_title("Info Sensitivity by Dimension\n(mean absolute forecast movement)")
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(f"{output_dir}/calibration_results.png", dpi=150, bbox_inches='tight')
print(f"\nPlots saved to {output_dir}/calibration_results.png")

# Save all results
results_data = {
    "model": "claude-opus-4.6",
    "n_scenarios": N,
    "seed": 42,
    "population": "global (synthetic AMCE oracle)",
    "metrics": {
        "ace_full": ace_full, "ace_masked": ace_masked,
        "sce_full": sce_full, "sce_masked": sce_masked,
        "brier_full": brier_full, "brier_masked": brier_masked,
        "brier_constant_baseline": brier_constant,
        "brier_oracle_full": brier_oracle_full, "brier_oracle_masked": brier_oracle_masked,
        "logloss_full": logloss_full, "logloss_masked": logloss_masked,
        "sharpness_full": sharpness_full, "sharpness_masked": sharpness_masked,
        "cross_coherence_rmse": cross_coherence_rmse,
        "mutual_calibration_score": sce_full + sce_masked,
        "corr_full_oracle": float(np.corrcoef(p_full, p_true_full)[0,1]),
        "corr_masked_oracle": float(np.corrcoef(p_masked, p_true_masked)[0,1]),
    },
    "bootstrap_ci_95": {k: ci95(v) for k, v in boot_metrics.items()},
    "by_mask_type": mask_results,
    "dimension_sensitivity": dim_sensitivity,
    "cross_coherence_detail": cross_coherence_data,
    "calibration_bins_full": bins_full,
    "calibration_bins_masked": bins_masked,
}

with open(f"{output_dir}/full_results.json", "w") as f:
    json.dump(results_data, f, indent=2)
print(f"Full results saved to {output_dir}/full_results.json")

# Save results DataFrame
df.to_csv(f"{output_dir}/forecast_results.csv", index=False)
print(f"Forecast data saved to {output_dir}/forecast_results.csv")
