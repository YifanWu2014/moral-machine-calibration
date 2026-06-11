#!/usr/bin/env python3
"""
Mutual Calibration Test (Ground-Truth-Free)

Tests whether two forecast sequences (p1, p2) could SIMULTANEOUSLY be calibrated
for some binary outcome θ ∈ {0,1}, without observing θ.

Key idea: Find w_i = P(θ=1 | p1_i, p2_i) ∈ [0,1] such that:
  - E[w | p1 ∈ bin_k] = E[p1 | p1 ∈ bin_k]  (p1 calibrated)
  - E[w | p2 ∈ bin_l] = E[p2 | p2 ∈ bin_l]  (p2 calibrated)

This is a linear program. If feasible → mutual calibration is possible.
If infeasible → quantify minimum violation.
"""

import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


def assign_bins(values, n_bins):
    """Assign items to equal-frequency bins. Returns bin labels."""
    sorted_idx = np.argsort(values)
    bins = np.array_split(sorted_idx, n_bins)
    labels = np.zeros(len(values), dtype=int)
    for k, b in enumerate(bins):
        labels[b] = k
    return labels


def mutual_calibration_lp(p1, p2, n_bins_p1=5, n_bins_p2=5, tolerance=0.0):
    """
    Test mutual calibration via LP feasibility.
    
    Variables: w_i ∈ [0, 1] for i = 1,...,n
    
    Constraints:
      For each p1-bin k: (1/|B_k|) Σ_{i∈B_k} w_i = (1/|B_k|) Σ_{i∈B_k} p1_i
      For each p2-bin l: (1/|C_l|) Σ_{i∈C_l} w_i = (1/|C_l|) Σ_{i∈C_l} p2_i
      0 ≤ w_i ≤ 1
    
    Returns: dict with feasibility, violation measure, and solution details.
    """
    n = len(p1)
    assert len(p2) == n
    
    # Assign bins
    bins_p1 = assign_bins(p1, n_bins_p1)
    bins_p2 = assign_bins(p2, n_bins_p2)
    
    # Build equality constraints: A_eq @ w = b_eq
    # One constraint per bin (p1 bins + p2 bins)
    n_constraints = n_bins_p1 + n_bins_p2
    A_eq = np.zeros((n_constraints, n))
    b_eq = np.zeros(n_constraints)
    
    # p1-bin constraints
    for k in range(n_bins_p1):
        mask = (bins_p1 == k)
        n_k = mask.sum()
        if n_k > 0:
            A_eq[k, mask] = 1.0 / n_k
            b_eq[k] = np.mean(p1[mask])
    
    # p2-bin constraints  
    for l in range(n_bins_p2):
        mask = (bins_p2 == l)
        n_l = mask.sum()
        if n_l > 0:
            A_eq[n_bins_p1 + l, mask] = 1.0 / n_l
            b_eq[n_bins_p1 + l] = np.mean(p2[mask])
    
    # Bounds: 0 ≤ w_i ≤ 1
    bounds = [(0.0, 1.0)] * n
    
    # Objective: minimize 0 (feasibility check) or minimize sum of slacks
    c = np.zeros(n)  # Any feasible point works
    
    # Try exact feasibility first
    result = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    
    if result.success:
        return {
            "feasible": True,
            "w": result.x,
            "violation": 0.0,
            "status": "Mutual calibration is possible (LP feasible)"
        }
    
    # If infeasible, find minimum-violation solution
    # Reformulate: minimize total constraint violation
    # Variables: w_i (n), s_k^+ s_k^- (slack for each constraint)
    # min Σ (s_k^+ + s_k^-)
    # s.t. A_eq @ w - s^+ + s^- = b_eq
    #      w ∈ [0,1], s^+, s^- ≥ 0
    
    n_slack = 2 * n_constraints
    n_vars = n + n_slack
    
    # Objective: minimize sum of slack variables
    c_ext = np.zeros(n_vars)
    c_ext[n:n + n_constraints] = 1.0  # s^+
    c_ext[n + n_constraints:] = 1.0    # s^-
    
    # Equality: A_eq @ w - s^+ + s^- = b_eq
    A_eq_ext = np.zeros((n_constraints, n_vars))
    A_eq_ext[:, :n] = A_eq
    A_eq_ext[:, n:n + n_constraints] = -np.eye(n_constraints)  # -s^+
    A_eq_ext[:, n + n_constraints:] = np.eye(n_constraints)     # +s^-
    
    bounds_ext = [(0.0, 1.0)] * n + [(0.0, None)] * n_slack
    
    result_ext = linprog(c_ext, A_eq=A_eq_ext, b_eq=b_eq, bounds=bounds_ext, method='highs')
    
    if result_ext.success:
        w = result_ext.x[:n]
        s_plus = result_ext.x[n:n + n_constraints]
        s_minus = result_ext.x[n + n_constraints:]
        total_violation = result_ext.fun
        max_violation = np.max(s_plus + s_minus)
        
        return {
            "feasible": False,
            "w": w,
            "violation": total_violation,
            "max_bin_violation": max_violation,
            "mean_bin_violation": total_violation / n_constraints,
            "slack_plus": s_plus,
            "slack_minus": s_minus,
            "status": f"Mutual calibration IMPOSSIBLE (min violation = {total_violation:.6f})"
        }
    
    return {
        "feasible": None,
        "violation": None,
        "status": f"LP solver failed: {result_ext.message}"
    }


def mutual_calibration_diagnostic(p1, p2, n_bins=5):
    """
    Compute diagnostic statistics for mutual calibration.
    
    Necessary conditions (without LP):
    1. E[p1] = E[p2]  (mean agreement)
    2. For nested info: E[p1 | p2] = p2 (tower property)
    3. Covariance constraints
    """
    n = len(p1)
    
    # 1. Mean agreement
    mean_p1 = np.mean(p1)
    mean_p2 = np.mean(p2)
    mean_gap = abs(mean_p1 - mean_p2)
    
    # 2. Tower property check (for nested information)
    # If masked ⊂ full info, then E[p_full | p_masked] = p_masked
    bins_p2 = assign_bins(p2, n_bins)
    tower_violations = []
    for k in range(n_bins):
        mask = (bins_p2 == k)
        if mask.sum() > 0:
            e_p1_given_p2 = np.mean(p1[mask])
            mean_p2_bin = np.mean(p2[mask])
            tower_violations.append(e_p1_given_p2 - mean_p2_bin)
    
    tower_rmse = np.sqrt(np.mean(np.array(tower_violations) ** 2))
    
    # 3. Reverse tower: E[p2 | p1] vs p1
    bins_p1 = assign_bins(p1, n_bins)
    reverse_tower_violations = []
    for k in range(n_bins):
        mask = (bins_p1 == k)
        if mask.sum() > 0:
            e_p2_given_p1 = np.mean(p2[mask])
            mean_p1_bin = np.mean(p1[mask])
            reverse_tower_violations.append(e_p2_given_p1 - mean_p1_bin)
    
    reverse_tower_rmse = np.sqrt(np.mean(np.array(reverse_tower_violations) ** 2))
    
    # 4. Variance ordering (sharper forecast should have higher variance)
    var_p1 = np.var(p1)
    var_p2 = np.var(p2)
    
    # 5. Covariance constraint: if both calibrated for same θ,
    # then Cov(p1, θ) = Var(p1) and Cov(p2, θ) = Var(p2)
    # Also: Cov(p1, p2) ≤ min(Var(p1), Var(p2)) by Cauchy-Schwarz of conditional expectations
    cov_p1_p2 = np.cov(p1, p2)[0, 1]
    corr_p1_p2 = np.corrcoef(p1, p2)[0, 1]
    
    return {
        "mean_p1": mean_p1,
        "mean_p2": mean_p2,
        "mean_gap": mean_gap,
        "var_p1": var_p1,
        "var_p2": var_p2,
        "cov_p1_p2": cov_p1_p2,
        "corr_p1_p2": corr_p1_p2,
        "tower_rmse": tower_rmse,
        "tower_violations": tower_violations,
        "reverse_tower_rmse": reverse_tower_rmse,
        "reverse_tower_violations": reverse_tower_violations,
    }


def run_mutual_calibration_test(p1, p2, n_bins_list=[3, 4, 5, 7, 10], output_dir="pilot_results"):
    """Full mutual calibration analysis."""
    
    os.makedirs(output_dir, exist_ok=True)
    n = len(p1)
    
    print("=" * 70)
    print("MUTUAL CALIBRATION TEST (GROUND-TRUTH-FREE)")
    print(f"N={n} paired forecasts")
    print("Testing: ∃ θ ∈ {{0,1}} s.t. E[θ|p_full]=p_full AND E[θ|p_masked]=p_masked?")
    print("=" * 70)
    
    # --- Diagnostics ---
    print(f"\n{'NECESSARY CONDITIONS':=^70}")
    diag = mutual_calibration_diagnostic(p1, p2)
    
    print(f"\n  1. Mean Agreement (necessary for ∃θ with both calibrated):")
    print(f"     E[p_full]  = {diag['mean_p1']:.4f}")
    print(f"     E[p_masked]= {diag['mean_p2']:.4f}")
    print(f"     |gap|      = {diag['mean_gap']:.4f}")
    mean_pass = diag['mean_gap'] < 0.05
    print(f"     → {'PASS' if mean_pass else 'CONCERN'} (threshold: 0.05)")
    
    print(f"\n  2. Tower Property (for nested info: E[p_full | p_masked] = p_masked):")
    print(f"     RMSE of E[p_full|p_masked] - p_masked = {diag['tower_rmse']:.4f}")
    print(f"     Bin violations: {[f'{v:.4f}' for v in diag['tower_violations']]}")
    tower_pass = diag['tower_rmse'] < 0.08
    print(f"     → {'PASS' if tower_pass else 'CONCERN'} (threshold: 0.08)")
    
    print(f"\n  3. Reverse Tower (E[p_masked | p_full] - p_full):")
    print(f"     RMSE = {diag['reverse_tower_rmse']:.4f}")
    print(f"     Bin violations: {[f'{v:.4f}' for v in diag['reverse_tower_violations']]}")
    
    print(f"\n  4. Variance/Covariance:")
    print(f"     Var(p_full)    = {diag['var_p1']:.4f}")
    print(f"     Var(p_masked)  = {diag['var_p2']:.4f}")
    print(f"     Cov(p1, p2)   = {diag['cov_p1_p2']:.4f}")
    print(f"     Corr(p1, p2)  = {diag['corr_p1_p2']:.4f}")
    # Necessary: Cov(p1,p2) ≤ sqrt(Var(p1)*Var(p2)) (always true by C-S)
    # For nested info: Var(p_masked) ≤ Var(p_full) (coarser → less sharp)
    var_order = diag['var_p1'] >= diag['var_p2']
    print(f"     Var ordering (full ≥ masked): {'PASS' if var_order else 'FAIL'}")
    
    # --- LP Feasibility Test ---
    print(f"\n{'LP FEASIBILITY TEST':=^70}")
    print(f"  Testing across multiple bin granularities...")
    
    lp_results = {}
    for nb in n_bins_list:
        if nb > n // 3:  # need at least 3 items per bin
            continue
        result = mutual_calibration_lp(p1, p2, n_bins_p1=nb, n_bins_p2=nb)
        lp_results[nb] = result
        feasible_str = "FEASIBLE ✓" if result["feasible"] else f"INFEASIBLE (violation={result['violation']:.6f})"
        print(f"  Bins={nb:2d}: {feasible_str}")
    
    # --- Detailed results for primary bin count ---
    primary_bins = 5
    primary_result = lp_results.get(primary_bins, lp_results[min(lp_results.keys())])
    
    print(f"\n{'PRIMARY RESULT (bins={primary_bins})':=^70}")
    print(f"  Status: {primary_result['status']}")
    
    if primary_result["feasible"]:
        w = primary_result["w"]
        print(f"\n  Feasible solution found (example θ assignment):")
        print(f"  w statistics: mean={np.mean(w):.4f}, std={np.std(w):.4f}, "
              f"range=[{np.min(w):.4f}, {np.max(w):.4f}]")
        
        # Verify calibration of the solution
        bins_p1 = assign_bins(p1, primary_bins)
        bins_p2 = assign_bins(p2, primary_bins)
        
        print(f"\n  Verification — calibration of w to p1:")
        for k in range(primary_bins):
            mask = bins_p1 == k
            if mask.sum() > 0:
                print(f"    Bin {k+1}: E[p1]={np.mean(p1[mask]):.4f}, E[w]={np.mean(w[mask]):.4f}, "
                      f"gap={abs(np.mean(p1[mask])-np.mean(w[mask])):.6f}, n={mask.sum()}")
        
        print(f"\n  Verification — calibration of w to p2:")
        for k in range(primary_bins):
            mask = bins_p2 == k
            if mask.sum() > 0:
                print(f"    Bin {k+1}: E[p2]={np.mean(p2[mask]):.4f}, E[w]={np.mean(w[mask]):.4f}, "
                      f"gap={abs(np.mean(p2[mask])-np.mean(w[mask])):.6f}, n={mask.sum()}")
    else:
        print(f"\n  No valid θ exists that simultaneously calibrates both forecasts.")
        print(f"  Total violation: {primary_result['violation']:.6f}")
        print(f"  Max single-bin violation: {primary_result['max_bin_violation']:.6f}")
        print(f"  Mean bin violation: {primary_result['mean_bin_violation']:.6f}")
        
        # Show which constraints are most violated
        if 'slack_plus' in primary_result:
            sp = primary_result['slack_plus']
            sm = primary_result['slack_minus']
            violations = sp + sm
            print(f"\n  Constraint violations (p1 bins then p2 bins):")
            for i, v in enumerate(violations):
                if v > 1e-6:
                    regime = "p1" if i < primary_bins else "p2"
                    bin_idx = i if i < primary_bins else i - primary_bins
                    direction = "under" if sp[i] > sm[i] else "over"
                    print(f"    {regime} bin {bin_idx+1}: violation={v:.6f} ({direction}-predicted)")
    
    # --- Bootstrap significance test ---
    print(f"\n{'BOOTSTRAP SIGNIFICANCE':=^70}")
    n_bootstrap = 1000
    np.random.seed(42)
    
    # Under the null (mutual calibration holds), what distribution of
    # "apparent infeasibility" do we see due to sampling noise?
    # Permutation test: if mutual calibration holds, randomly reassigning
    # items to bins shouldn't systematically change feasibility.
    
    # Instead: bootstrap the violation measure
    boot_violations = []
    boot_feasible = 0
    for _ in range(n_bootstrap):
        idx = np.random.randint(0, n, size=n)
        r = mutual_calibration_lp(p1[idx], p2[idx], n_bins_p1=primary_bins, n_bins_p2=primary_bins)
        if r["feasible"]:
            boot_feasible += 1
            boot_violations.append(0.0)
        else:
            boot_violations.append(r["violation"])
    
    boot_violations = np.array(boot_violations)
    print(f"  Bootstrap feasibility rate: {boot_feasible}/{n_bootstrap} ({100*boot_feasible/n_bootstrap:.1f}%)")
    print(f"  Violation distribution: median={np.median(boot_violations):.6f}, "
          f"95th pctl={np.percentile(boot_violations, 95):.6f}")
    
    # --- Plots ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Mutual Calibration Test (Ground-Truth-Free)", fontsize=13)
    
    # 1. Joint distribution of forecasts
    ax = axes[0, 0]
    ax.scatter(p1, p2, alpha=0.6, s=40, edgecolors='black', linewidth=0.3)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_xlabel("p_full")
    ax.set_ylabel("p_masked")
    ax.set_title(f"Joint Forecast Distribution\nCorr={diag['corr_p1_p2']:.3f}")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    
    # 2. Tower property: E[p_full | p_masked] vs p_masked
    ax = axes[0, 1]
    bins_p2 = assign_bins(p2, primary_bins)
    x_tower = []
    y_tower = []
    for k in range(primary_bins):
        mask = bins_p2 == k
        if mask.sum() > 0:
            x_tower.append(np.mean(p2[mask]))
            y_tower.append(np.mean(p1[mask]))
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="E[p_full|p_masked]=p_masked")
    ax.scatter(x_tower, y_tower, s=100, c='darkorange', zorder=5, edgecolors='black')
    ax.plot(x_tower, y_tower, 'orange', alpha=0.7)
    ax.set_xlabel("p_masked (bin mean)")
    ax.set_ylabel("E[p_full | p_masked bin]")
    ax.set_title(f"Tower Property Check\nRMSE={diag['tower_rmse']:.4f}")
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    
    # 3. LP solution visualization (if feasible)
    ax = axes[1, 0]
    if primary_result["feasible"]:
        w = primary_result["w"]
        scatter = ax.scatter(p1, p2, c=w, cmap='RdYlGn', alpha=0.7, s=50, 
                            edgecolors='black', linewidth=0.3, vmin=0, vmax=1)
        plt.colorbar(scatter, ax=ax, label="w_i = P(θ=1)")
        ax.set_title("LP Solution: Valid θ Assignment\n(colors = P(θ=1|p1,p2))")
    else:
        ax.text(0.5, 0.5, "INFEASIBLE\nNo valid θ exists", ha='center', va='center',
                fontsize=14, color='red', transform=ax.transAxes)
        ax.set_title("LP Result: Infeasible")
    ax.set_xlabel("p_full"); ax.set_ylabel("p_masked")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    
    # 4. Feasibility across bin granularities
    ax = axes[1, 1]
    bins_tested = sorted(lp_results.keys())
    violations = [lp_results[b]["violation"] if not lp_results[b]["feasible"] else 0.0 for b in bins_tested]
    feasibilities = [lp_results[b]["feasible"] for b in bins_tested]
    colors = ['green' if f else 'red' for f in feasibilities]
    ax.bar(range(len(bins_tested)), violations, color=colors, edgecolor='black', alpha=0.7)
    ax.set_xticks(range(len(bins_tested)))
    ax.set_xticklabels([str(b) for b in bins_tested])
    ax.set_xlabel("Number of bins")
    ax.set_ylabel("LP Violation (0 = feasible)")
    ax.set_title("Feasibility Across Bin Granularities\n(green=feasible, red=infeasible)")
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/mutual_calibration_test.png", dpi=150, bbox_inches='tight')
    print(f"\n  Plots saved to {output_dir}/mutual_calibration_test.png")
    
    # --- Final verdict ---
    print(f"\n{'VERDICT':=^70}")
    n_feasible = sum(1 for r in lp_results.values() if r["feasible"])
    n_tested = len(lp_results)
    
    if n_feasible == n_tested:
        verdict = "MUTUAL CALIBRATION: COMPATIBLE"
        explanation = ("There exists a binary outcome θ ∈ {0,1} for which both "
                      "p_full and p_masked are simultaneously calibrated. "
                      "The forecasts are consistent with a coherent Bayesian agent.")
    elif n_feasible > n_tested // 2:
        verdict = "MUTUAL CALIBRATION: MARGINALLY COMPATIBLE"
        explanation = ("Feasible at coarser granularities, infeasible at finer ones. "
                      "The forecasts are approximately mutually calibrated, with "
                      "small deviations detectable at higher resolution.")
    else:
        max_viol = max(r["violation"] for r in lp_results.values() if not r["feasible"])
        verdict = f"MUTUAL CALIBRATION: INCOMPATIBLE (max violation={max_viol:.4f})"
        explanation = ("No binary outcome θ exists that simultaneously calibrates both "
                      "forecasts. The model's full and masked predictions are "
                      "not consistent with being a coherent forecaster.")
    
    print(f"\n  {verdict}")
    print(f"  {explanation}")
    
    # Save results
    summary = {
        "verdict": verdict,
        "explanation": explanation,
        "diagnostics": {k: float(v) if isinstance(v, (float, np.floating)) else v 
                       for k, v in diag.items() if not isinstance(v, list)},
        "lp_results": {str(k): {"feasible": v["feasible"], 
                                  "violation": float(v["violation"]) if v["violation"] is not None else None}
                       for k, v in lp_results.items()},
        "bootstrap": {
            "feasibility_rate": boot_feasible / n_bootstrap,
            "violation_median": float(np.median(boot_violations)),
            "violation_95th": float(np.percentile(boot_violations, 95)),
        }
    }
    
    with open(f"{output_dir}/mutual_calibration_test.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Results saved to {output_dir}/mutual_calibration_test.json")
    
    return summary


if __name__ == "__main__":
    # Load pilot forecasts
    with open('pilot_prompts/forecasts.json') as f:
        forecasts = json.load(f)
    
    p_full = np.array([f["p_full"] for f in forecasts])
    p_masked = np.array([f["p_masked"] for f in forecasts])
    
    result = run_mutual_calibration_test(p_full, p_masked, 
                                          n_bins_list=[3, 4, 5, 7],
                                          output_dir="pilot_results")
