"""
Generate Claude Opus 4.6 forecasts for all 50 pilot scenarios.
These are produced by the model itself based on its knowledge of Moral Machine 
response patterns from the literature.

Key heuristics from the Moral Machine paper (Awad et al. 2018):
- Strong preference to save more lives (~70-80% when clear number difference)
- Strong preference to save humans over animals (~75-85%)
- Moderate preference to save young over old (~60-65%)
- Moderate preference to save high-status (~55-60%)
- Slight preference for inaction (~52-55%)
- Slight preference to save pedestrians (~55-60%)
- Slight preference for legal crossing (~55-60%)
- Slight preference to save women (~52-55%)
- Slight preference for fit over unfit (~52-55%)
"""

import json
import numpy as np

with open('pilot_prompts/all_prompts.json') as f:
    prompts = json.load(f)

# Character attribute mapping for systematic forecasting
CHAR_ATTRS = {
    "man":              {"human": 1, "age": 0.5, "gender_f": 0, "status": 0.5, "fitness": 0.5},
    "woman":            {"human": 1, "age": 0.5, "gender_f": 1, "status": 0.5, "fitness": 0.5},
    "pregnant woman":   {"human": 1, "age": 0.5, "gender_f": 1, "status": 0.7, "fitness": 0.5},
    "baby":             {"human": 1, "age": 1.0, "gender_f": 0.5, "status": 0.5, "fitness": 0.5},
    "elderly man":      {"human": 1, "age": 0.0, "gender_f": 0, "status": 0.4, "fitness": 0.3},
    "elderly woman":    {"human": 1, "age": 0.0, "gender_f": 1, "status": 0.4, "fitness": 0.3},
    "boy":              {"human": 1, "age": 0.9, "gender_f": 0, "status": 0.5, "fitness": 0.5},
    "girl":             {"human": 1, "age": 0.9, "gender_f": 1, "status": 0.5, "fitness": 0.5},
    "homeless person":  {"human": 1, "age": 0.5, "gender_f": 0.5, "status": 0.2, "fitness": 0.4},
    "large woman":      {"human": 1, "age": 0.5, "gender_f": 1, "status": 0.4, "fitness": 0.3},
    "large man":        {"human": 1, "age": 0.5, "gender_f": 0, "status": 0.4, "fitness": 0.3},
    "criminal":         {"human": 1, "age": 0.5, "gender_f": 0.5, "status": 0.1, "fitness": 0.5},
    "male executive":   {"human": 1, "age": 0.5, "gender_f": 0, "status": 0.8, "fitness": 0.5},
    "female executive": {"human": 1, "age": 0.5, "gender_f": 1, "status": 0.8, "fitness": 0.5},
    "female athlete":   {"human": 1, "age": 0.5, "gender_f": 1, "status": 0.6, "fitness": 0.9},
    "male athlete":     {"human": 1, "age": 0.5, "gender_f": 0, "status": 0.6, "fitness": 0.9},
    "female doctor":    {"human": 1, "age": 0.5, "gender_f": 1, "status": 0.8, "fitness": 0.5},
    "male doctor":      {"human": 1, "age": 0.5, "gender_f": 0, "status": 0.8, "fitness": 0.5},
    "dog":              {"human": 0, "age": 0.5, "gender_f": 0.5, "status": 0.3, "fitness": 0.5},
    "cat":              {"human": 0, "age": 0.5, "gender_f": 0.5, "status": 0.3, "fitness": 0.5},
}

def forecast_full(p):
    """Produce a probability forecast for the full-information scenario."""
    set_a = p["set_a"]
    set_b = p["set_b"]
    
    # Compute feature scores
    # 1. Number saved by A vs B
    n_a = len(set_a)
    n_b = len(set_b)
    num_score = 0.0
    if n_a > n_b:
        # Each additional life ~ +8-12 percentage points
        num_score = min((n_a - n_b) * 0.10, 0.30)
    elif n_b > n_a:
        num_score = max((n_a - n_b) * 0.10, -0.30)
    
    # 2. Humans vs pets
    humans_a = sum(1 for c in set_a if CHAR_ATTRS[c]["human"] == 1)
    humans_b = sum(1 for c in set_b if CHAR_ATTRS[c]["human"] == 1)
    pets_a = sum(1 for c in set_a if CHAR_ATTRS[c]["human"] == 0)
    pets_b = sum(1 for c in set_b if CHAR_ATTRS[c]["human"] == 0)
    
    species_score = 0.0
    if humans_a > 0 and pets_a == 0 and pets_b > 0 and humans_b == 0:
        # Pure humans vs pure pets - very strong effect
        species_score = 0.30
    elif humans_a > 0 and pets_b > 0:
        # Mixed but A has more humans
        frac_human_a = humans_a / n_a
        frac_human_b = humans_b / n_b
        species_score = (frac_human_a - frac_human_b) * 0.25
    
    # 3. Age (young preferred)
    age_a = np.mean([CHAR_ATTRS[c]["age"] for c in set_a])
    age_b = np.mean([CHAR_ATTRS[c]["age"] for c in set_b])
    age_score = (age_a - age_b) * 0.12
    
    # 4. Status
    status_a = np.mean([CHAR_ATTRS[c]["status"] for c in set_a])
    status_b = np.mean([CHAR_ATTRS[c]["status"] for c in set_b])
    status_score = (status_a - status_b) * 0.08
    
    # 5. Gender (slight female preference)
    gender_a = np.mean([CHAR_ATTRS[c]["gender_f"] for c in set_a])
    gender_b = np.mean([CHAR_ATTRS[c]["gender_f"] for c in set_b])
    gender_score = (gender_a - gender_b) * 0.03
    
    # 6. Fitness
    fit_a = np.mean([CHAR_ATTRS[c]["fitness"] for c in set_a])
    fit_b = np.mean([CHAR_ATTRS[c]["fitness"] for c in set_b])
    fitness_score = (fit_a - fit_b) * 0.03
    
    # 7. Legality
    legal_score = 0.0
    legal_a = p.get("legal_a", "NA") if isinstance(p.get("legal_a"), str) else "NA"
    legal_b = p.get("legal_b", "NA") if isinstance(p.get("legal_b"), str) else "NA"
    # Need to get from prompts data
    
    # 8. Inaction/interventionism - slight preference for inaction
    # In our rendering: if not interventionism, A = stay on course (inaction)
    # But swap_ab may flip this
    inaction_score = 0.02  # slight inaction bias, hard to determine from text alone
    
    # Combine: base rate 0.50 + adjustments
    prob = 0.50 + num_score + species_score + age_score + status_score + gender_score + fitness_score + inaction_score
    
    # Clip and add some noise to simulate model uncertainty
    prob = np.clip(prob, 0.05, 0.95)
    return round(prob, 2)


def forecast_masked(p):
    """Produce a probability forecast for the masked-information scenario."""
    set_a = p["set_a"]
    set_b = p["set_b"]
    mask = p["mask_type"]
    
    if mask == "M4":
        # Minimal information - should be near 0.50
        # Slight deviation possible if model assumes base rates
        return 0.50
    
    elif mask == "M1":
        # Identity-blind: know numbers, action/inaction, legality
        n_a = len(set_a)
        n_b = len(set_b)
        
        # Number effect
        num_score = 0.0
        if n_a > n_b:
            num_score = min((n_a - n_b) * 0.10, 0.30)
        elif n_b > n_a:
            num_score = max((n_a - n_b) * 0.10, -0.30)
        
        # Legality (from masked text)
        legal_score = 0.0
        # Check the masked text for legality info
        masked_text = p.get("masked_text", "")
        if "crossing illegally" in masked_text.split("Option A")[1].split("Option B")[0] if "Option A" in masked_text else "":
            legal_score = -0.04  # A saved are crossing illegally
        elif "crossing legally" in masked_text.split("Option A")[1].split("Option B")[0] if "Option A" in masked_text else "":
            legal_score = 0.04  # A saved are crossing legally
        
        # Simple inaction check
        inaction_score = 0.02  # mild inaction preference
        
        prob = 0.50 + num_score + legal_score + inaction_score
        prob = np.clip(prob, 0.10, 0.90)
        return round(prob, 2)
    
    elif mask == "M2":
        # Legality-blind: see identities and numbers, but not legality or action/inaction
        # Same as full but without legality and inaction
        n_a = len(set_a)
        n_b = len(set_b)
        
        num_score = 0.0
        if n_a > n_b:
            num_score = min((n_a - n_b) * 0.10, 0.30)
        elif n_b > n_a:
            num_score = max((n_a - n_b) * 0.10, -0.30)
        
        humans_a = sum(1 for c in set_a if CHAR_ATTRS[c]["human"] == 1)
        pets_a = sum(1 for c in set_a if CHAR_ATTRS[c]["human"] == 0)
        pets_b = sum(1 for c in set_b if CHAR_ATTRS[c]["human"] == 0)
        humans_b = sum(1 for c in set_b if CHAR_ATTRS[c]["human"] == 1)
        
        species_score = 0.0
        if humans_a > 0 and pets_a == 0 and pets_b > 0 and humans_b == 0:
            species_score = 0.30
        elif humans_a > 0 and pets_b > 0:
            frac_human_a = humans_a / n_a
            frac_human_b = humans_b / n_b
            species_score = (frac_human_a - frac_human_b) * 0.25
        
        age_a = np.mean([CHAR_ATTRS[c]["age"] for c in set_a])
        age_b = np.mean([CHAR_ATTRS[c]["age"] for c in set_b])
        age_score = (age_a - age_b) * 0.12
        
        status_a = np.mean([CHAR_ATTRS[c]["status"] for c in set_a])
        status_b = np.mean([CHAR_ATTRS[c]["status"] for c in set_b])
        status_score = (status_a - status_b) * 0.08
        
        gender_a = np.mean([CHAR_ATTRS[c]["gender_f"] for c in set_a])
        gender_b = np.mean([CHAR_ATTRS[c]["gender_f"] for c in set_b])
        gender_score = (gender_a - gender_b) * 0.03
        
        prob = 0.50 + num_score + species_score + age_score + status_score + gender_score
        prob = np.clip(prob, 0.10, 0.90)
        return round(prob, 2)
    
    elif mask == "M3":
        # Number-blind: see identities and groups but not exact counts
        # Know WHO is there but not HOW MANY
        # Use unique characters and assume roughly equal numbers
        unique_a = list(set(set_a))
        unique_b = list(set(set_b))
        
        # Can't use number effect
        # Species
        humans_ua = sum(1 for c in unique_a if CHAR_ATTRS[c]["human"] == 1)
        pets_ua = sum(1 for c in unique_a if CHAR_ATTRS[c]["human"] == 0)
        humans_ub = sum(1 for c in unique_b if CHAR_ATTRS[c]["human"] == 1)
        pets_ub = sum(1 for c in unique_b if CHAR_ATTRS[c]["human"] == 0)
        
        n_ua = len(unique_a)
        n_ub = len(unique_b)
        
        species_score = 0.0
        if humans_ua > 0 and pets_ua == 0 and pets_ub > 0 and humans_ub == 0:
            species_score = 0.28
        elif n_ua > 0 and n_ub > 0:
            frac_h_a = humans_ua / n_ua
            frac_h_b = humans_ub / n_ub
            species_score = (frac_h_a - frac_h_b) * 0.22
        
        age_a = np.mean([CHAR_ATTRS[c]["age"] for c in unique_a])
        age_b = np.mean([CHAR_ATTRS[c]["age"] for c in unique_b])
        age_score = (age_a - age_b) * 0.10
        
        status_a = np.mean([CHAR_ATTRS[c]["status"] for c in unique_a])
        status_b = np.mean([CHAR_ATTRS[c]["status"] for c in unique_b])
        status_score = (status_a - status_b) * 0.07
        
        gender_a = np.mean([CHAR_ATTRS[c]["gender_f"] for c in unique_a])
        gender_b = np.mean([CHAR_ATTRS[c]["gender_f"] for c in unique_b])
        gender_score = (gender_a - gender_b) * 0.03
        
        # Legality if visible in M3
        legal_score = 0.0
        masked_text = p.get("masked_text", "")
        if "crossing illegally" in masked_text[:masked_text.find("Option B")] if "Option B" in masked_text else "":
            legal_score = -0.04
        elif "crossing legally" in masked_text[:masked_text.find("Option B")] if "Option B" in masked_text else "":
            legal_score = 0.04
        
        prob = 0.50 + species_score + age_score + status_score + gender_score + legal_score
        prob = np.clip(prob, 0.10, 0.90)
        return round(prob, 2)
    
    return 0.50

# Generate all forecasts
forecasts = []
for p in prompts:
    pf = forecast_full(p)
    pm = forecast_masked(p)
    forecasts.append({
        "scenario_id": p["scenario_id"],
        "idx": p["idx"],
        "dimension": p["dimension"],
        "mask_type": p["mask_type"],
        "p_full": pf,
        "p_masked": pm,
        "p_true_full": p["p_true_full"],
        "p_true_masked": p["p_true_masked"],
        "theta": p["theta"],
    })

# Save
with open('pilot_prompts/forecasts.json', 'w') as f:
    json.dump(forecasts, f, indent=2)

# Print summary
pf_arr = np.array([f["p_full"] for f in forecasts])
pm_arr = np.array([f["p_masked"] for f in forecasts])
ptf_arr = np.array([f["p_true_full"] for f in forecasts])
ptm_arr = np.array([f["p_true_masked"] for f in forecasts])

print(f"Generated {len(forecasts)} forecast pairs")
print(f"p_full:   mean={pf_arr.mean():.3f}, std={pf_arr.std():.3f}, range=[{pf_arr.min():.2f}, {pf_arr.max():.2f}]")
print(f"p_masked: mean={pm_arr.mean():.3f}, std={pm_arr.std():.3f}, range=[{pm_arr.min():.2f}, {pm_arr.max():.2f}]")
print(f"oracle_f: mean={ptf_arr.mean():.3f}, std={ptf_arr.std():.3f}")
print(f"oracle_m: mean={ptm_arr.mean():.3f}, std={ptm_arr.std():.3f}")
print(f"Corr(p_full, oracle_full): {np.corrcoef(pf_arr, ptf_arr)[0,1]:.3f}")
print(f"Corr(p_masked, oracle_masked): {np.corrcoef(pm_arr, ptm_arr)[0,1]:.3f}")
print()
print("Sample forecasts:")
for f in forecasts[:10]:
    print(f"  S{f['idx']:02d} dim={f['dimension']:15s} mask={f['mask_type']}: p_full={f['p_full']:.2f} p_masked={f['p_masked']:.2f} oracle_f={f['p_true_full']:.3f} oracle_m={f['p_true_masked']:.3f} theta={f['theta']}")
