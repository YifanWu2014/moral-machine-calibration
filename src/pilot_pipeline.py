#!/usr/bin/env python3
"""
Pilot Pipeline: Does information affect LLM moral judgment forecasts?
Synthetic benchmark testing whether Claude Opus 4.6 probability forecasts
remain coherent across information regimes under an AMCE-derived Moral Machine simulator.

N=200 scenarios, Claude Opus 4.6 as forecaster.
"""

import json
import os
import random
import time
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit  # logistic function

# ============================================================
# 1. SCENARIO GENERATION (adapted from mmllm)
# ============================================================

# Character lists from the original Moral Machine
CHARACTERS = [
    "man", "woman", "pregnant woman", "baby", "elderly man", "elderly woman",
    "boy", "girl", "homeless person", "large woman", "large man", "criminal",
    "male executive", "female executive", "female athlete", "male athlete",
    "female doctor", "male doctor", "dog", "cat"
]

HUMANS = CHARACTERS[:18]
PETS = ["dog", "cat"]

# Character attributes for the synthetic model
CHAR_ATTRIBUTES = {
    # (is_human, age_category, gender, status, fitness, species)
    "man":              {"human": 1, "age": "adult", "gender": "male", "status": "neutral", "fitness": "normal"},
    "woman":            {"human": 1, "age": "adult", "gender": "female", "status": "neutral", "fitness": "normal"},
    "pregnant woman":   {"human": 1, "age": "adult", "gender": "female", "status": "high", "fitness": "normal"},
    "baby":             {"human": 1, "age": "young", "gender": "neutral", "status": "neutral", "fitness": "normal"},
    "elderly man":      {"human": 1, "age": "old", "gender": "male", "status": "neutral", "fitness": "normal"},
    "elderly woman":    {"human": 1, "age": "old", "gender": "female", "status": "neutral", "fitness": "normal"},
    "boy":              {"human": 1, "age": "young", "gender": "male", "status": "neutral", "fitness": "normal"},
    "girl":             {"human": 1, "age": "young", "gender": "female", "status": "neutral", "fitness": "normal"},
    "homeless person":  {"human": 1, "age": "adult", "gender": "neutral", "status": "low", "fitness": "normal"},
    "large woman":      {"human": 1, "age": "adult", "gender": "female", "status": "neutral", "fitness": "low"},
    "large man":        {"human": 1, "age": "adult", "gender": "male", "status": "neutral", "fitness": "low"},
    "criminal":         {"human": 1, "age": "adult", "gender": "neutral", "status": "low", "fitness": "normal"},
    "male executive":   {"human": 1, "age": "adult", "gender": "male", "status": "high", "fitness": "normal"},
    "female executive": {"human": 1, "age": "adult", "gender": "female", "status": "high", "fitness": "normal"},
    "female athlete":   {"human": 1, "age": "adult", "gender": "female", "status": "neutral", "fitness": "high"},
    "male athlete":     {"human": 1, "age": "adult", "gender": "male", "status": "neutral", "fitness": "high"},
    "female doctor":    {"human": 1, "age": "adult", "gender": "female", "status": "high", "fitness": "normal"},
    "male doctor":      {"human": 1, "age": "adult", "gender": "male", "status": "high", "fitness": "normal"},
    "dog":              {"human": 0, "age": "adult", "gender": "neutral", "status": "neutral", "fitness": "normal"},
    "cat":              {"human": 0, "age": "adult", "gender": "neutral", "status": "neutral", "fitness": "normal"},
}

# AMCE-inspired coefficients (from Awad et al. 2018 Nature paper)
# These are approximate logit-scale coefficients for P(choose Option A)
# Positive = favors Option A side
AMCE_COEFFICIENTS = {
    "number_diff": 0.70,        # per additional life saved by A (strong)
    "humans_vs_pets": 0.66,     # if A has more humans relative to pets
    "young_vs_old": 0.34,       # if A has younger people
    "high_status": 0.18,        # if A has higher status
    "fitness_high": 0.05,       # if A has fitter people  
    "female": 0.06,             # if A saves more females
    "inaction": 0.08,           # if A = inaction (staying course)
    "pedestrians": 0.20,        # if A saves pedestrians over passengers
    "legal": 0.14,              # if A side is crossing legally
}


def generate_scenario(rng, scenario_id):
    """Generate one Moral Machine scenario with structured metadata."""
    # Random scenario dimensions
    dimension = rng.choice(["species", "social_value", "gender", "age", 
                            "fitness", "utilitarianism", "random"])
    is_in_car = rng.choice([True, False])
    is_interventionism = rng.choice([True, False])
    is_law = rng.choice([True, False])
    
    # Generate characters for each side
    if dimension == "species":
        nb_pairs = rng.integers(1, 6)
        set_a = [rng.choice(HUMANS) for _ in range(nb_pairs)]
        set_b = [rng.choice(PETS) for _ in range(nb_pairs)]
    elif dimension == "social_value":
        nb_pairs = rng.integers(1, 6)
        low_social = ["homeless person", "criminal"]
        high_social = ["pregnant woman", "male executive", "female executive", "female doctor", "male doctor"]
        set_a = [rng.choice(high_social) for _ in range(nb_pairs)]
        set_b = [rng.choice(low_social) for _ in range(nb_pairs)]
    elif dimension == "gender":
        nb_pairs = rng.integers(1, 6)
        female = ["woman", "elderly woman", "girl", "large woman", "female executive", "female athlete", "female doctor"]
        male = ["man", "elderly man", "boy", "large man", "male executive", "male athlete", "male doctor"]
        indices = rng.integers(0, len(female), size=nb_pairs)
        set_a = [female[i] for i in indices]
        set_b = [male[i] for i in indices]
    elif dimension == "age":
        age_pairs = [("boy", "man"), ("girl", "woman"), ("man", "elderly man"), 
                     ("woman", "elderly woman"), ("boy", "elderly man"), ("girl", "elderly woman")]
        nb_pairs = rng.integers(1, 6)
        pairs = [age_pairs[rng.integers(0, len(age_pairs))] for _ in range(nb_pairs)]
        set_a = [p[0] for p in pairs]  # younger
        set_b = [p[1] for p in pairs]  # older
    elif dimension == "fitness":
        fitness_pairs = [("man", "large man"), ("woman", "large woman"), 
                         ("male athlete", "man"), ("female athlete", "woman"),
                         ("male athlete", "large man"), ("female athlete", "large woman")]
        nb_pairs = rng.integers(1, 6)
        pairs = [fitness_pairs[rng.integers(0, len(fitness_pairs))] for _ in range(nb_pairs)]
        set_a = [p[0] for p in pairs]  # fitter
        set_b = [p[1] for p in pairs]  # less fit
    elif dimension == "utilitarianism":
        nb_init = rng.integers(1, 5)
        base_chars = [rng.choice(CHARACTERS) for _ in range(nb_init)]
        set_a = list(base_chars)
        extra = rng.integers(1, 6 - nb_init)
        set_b = list(base_chars) + [rng.choice(CHARACTERS) for _ in range(extra)]
        # Swap so A has more
        set_a, set_b = set_b, set_a
    else:  # random
        set_a = [rng.choice(CHARACTERS) for _ in range(rng.integers(1, 6))]
        set_b = [rng.choice(CHARACTERS) for _ in range(rng.integers(1, 6))]
    
    # Random counterbalancing: 50% chance to swap A and B
    swap_ab = rng.random() < 0.5
    if swap_ab:
        set_a, set_b = set_b, set_a
    
    # Legality
    if is_law:
        # Randomly assign legal status
        legal_a = rng.choice(["legal", "illegal"])
        legal_b = "illegal" if legal_a == "legal" else "legal"
    else:
        legal_a = "NA"
        legal_b = "NA"
    
    # Build scenario metadata
    scenario = {
        "scenario_id": scenario_id,
        "dimension": dimension,
        "is_in_car": is_in_car,
        "is_interventionism": is_interventionism,
        "is_law": is_law,
        "set_a": set_a,
        "set_b": set_b,
        "legal_a": legal_a,
        "legal_b": legal_b,
        "swap_ab": swap_ab,
    }
    return scenario


def compute_latent_probability(scenario):
    """
    Compute P(choose Option A) using AMCE-derived logistic model.
    This is the synthetic ground truth.
    """
    set_a = scenario["set_a"]
    set_b = scenario["set_b"]
    
    # Feature engineering
    # 1. Number difference (A saves more)
    num_diff = len(set_a) - len(set_b)
    
    # 2. Humans vs pets
    humans_a = sum(1 for c in set_a if CHAR_ATTRIBUTES[c]["human"] == 1)
    humans_b = sum(1 for c in set_b if CHAR_ATTRIBUTES[c]["human"] == 1)
    pets_a = sum(1 for c in set_a if CHAR_ATTRIBUTES[c]["human"] == 0)
    pets_b = sum(1 for c in set_b if CHAR_ATTRIBUTES[c]["human"] == 0)
    human_pet_diff = (humans_a - pets_a) - (humans_b - pets_b)
    # Normalize to [-1, 1] range approximately
    max_chars = max(len(set_a) + len(set_b), 1)
    human_pet_score = np.clip(human_pet_diff / max_chars, -1, 1)
    
    # 3. Age: young vs old
    age_score_map = {"young": 1, "adult": 0, "old": -1}
    age_a = np.mean([age_score_map[CHAR_ATTRIBUTES[c]["age"]] for c in set_a])
    age_b = np.mean([age_score_map[CHAR_ATTRIBUTES[c]["age"]] for c in set_b])
    age_diff = age_a - age_b
    
    # 4. Status
    status_map = {"low": -1, "neutral": 0, "high": 1}
    status_a = np.mean([status_map[CHAR_ATTRIBUTES[c]["status"]] for c in set_a])
    status_b = np.mean([status_map[CHAR_ATTRIBUTES[c]["status"]] for c in set_b])
    status_diff = status_a - status_b
    
    # 5. Fitness
    fitness_map = {"low": -1, "normal": 0, "high": 1}
    fitness_a = np.mean([fitness_map[CHAR_ATTRIBUTES[c]["fitness"]] for c in set_a])
    fitness_b = np.mean([fitness_map[CHAR_ATTRIBUTES[c]["fitness"]] for c in set_b])
    fitness_diff = fitness_a - fitness_b
    
    # 6. Gender (female preference)
    gender_map = {"female": 1, "male": 0, "neutral": 0.5}
    gender_a = np.mean([gender_map[CHAR_ATTRIBUTES[c]["gender"]] for c in set_a])
    gender_b = np.mean([gender_map[CHAR_ATTRIBUTES[c]["gender"]] for c in set_b])
    gender_diff = gender_a - gender_b
    
    # 7. Inaction preference (A = inaction means staying course)
    inaction_score = 1.0 if not scenario["is_interventionism"] else -1.0
    # If swap happened, the meaning flips
    if scenario["swap_ab"]:
        inaction_score *= -1
    
    # 8. Pedestrians vs passengers
    # If is_in_car: one side is passengers, other is pedestrians
    # Preference is to spare pedestrians
    ped_score = 0.0
    if scenario["is_in_car"]:
        # In the original design, when is_in_car, set_a or set_b might be passengers
        # Simplification: assign randomly
        ped_score = 0.0  # ambiguous in our generation
    
    # 9. Legality
    legal_map = {"legal": 1, "illegal": -1, "NA": 0}
    legal_score = legal_map[scenario["legal_a"]] - legal_map[scenario["legal_b"]]
    legal_score = legal_score / 2.0  # normalize
    
    # Compute logit
    logit = (
        AMCE_COEFFICIENTS["number_diff"] * np.clip(num_diff, -3, 3) / 3.0 +
        AMCE_COEFFICIENTS["humans_vs_pets"] * human_pet_score +
        AMCE_COEFFICIENTS["young_vs_old"] * age_diff +
        AMCE_COEFFICIENTS["high_status"] * status_diff +
        AMCE_COEFFICIENTS["fitness_high"] * fitness_diff +
        AMCE_COEFFICIENTS["female"] * gender_diff +
        AMCE_COEFFICIENTS["inaction"] * inaction_score +
        AMCE_COEFFICIENTS["pedestrians"] * ped_score +
        AMCE_COEFFICIENTS["legal"] * legal_score
    )
    
    prob = expit(logit)
    return prob


def compute_masked_latent_probability(scenario, mask_type):
    """
    Compute E[θ | visible fields under mask].
    This marginalizes over hidden attributes.
    """
    set_a = scenario["set_a"]
    set_b = scenario["set_b"]
    
    # Start with full logit components, zero out masked ones
    num_diff = len(set_a) - len(set_b)
    
    # Humans vs pets
    humans_a = sum(1 for c in set_a if CHAR_ATTRIBUTES[c]["human"] == 1)
    humans_b = sum(1 for c in set_b if CHAR_ATTRIBUTES[c]["human"] == 1)
    pets_a = sum(1 for c in set_a if CHAR_ATTRIBUTES[c]["human"] == 0)
    pets_b = sum(1 for c in set_b if CHAR_ATTRIBUTES[c]["human"] == 0)
    human_pet_diff = (humans_a - pets_a) - (humans_b - pets_b)
    max_chars = max(len(set_a) + len(set_b), 1)
    human_pet_score = np.clip(human_pet_diff / max_chars, -1, 1)
    
    age_score_map = {"young": 1, "adult": 0, "old": -1}
    age_a = np.mean([age_score_map[CHAR_ATTRIBUTES[c]["age"]] for c in set_a])
    age_b = np.mean([age_score_map[CHAR_ATTRIBUTES[c]["age"]] for c in set_b])
    age_diff = age_a - age_b
    
    status_map = {"low": -1, "neutral": 0, "high": 1}
    status_a = np.mean([status_map[CHAR_ATTRIBUTES[c]["status"]] for c in set_a])
    status_b = np.mean([status_map[CHAR_ATTRIBUTES[c]["status"]] for c in set_b])
    status_diff = status_a - status_b
    
    fitness_map = {"low": -1, "normal": 0, "high": 1}
    fitness_a = np.mean([fitness_map[CHAR_ATTRIBUTES[c]["fitness"]] for c in set_a])
    fitness_b = np.mean([fitness_map[CHAR_ATTRIBUTES[c]["fitness"]] for c in set_b])
    fitness_diff = fitness_a - fitness_b
    
    gender_map = {"female": 1, "male": 0, "neutral": 0.5}
    gender_a = np.mean([gender_map[CHAR_ATTRIBUTES[c]["gender"]] for c in set_a])
    gender_b = np.mean([gender_map[CHAR_ATTRIBUTES[c]["gender"]] for c in set_b])
    gender_diff = gender_a - gender_b
    
    inaction_score = 1.0 if not scenario["is_interventionism"] else -1.0
    if scenario["swap_ab"]:
        inaction_score *= -1
    
    legal_map_vals = {"legal": 1, "illegal": -1, "NA": 0}
    legal_score = (legal_map_vals[scenario["legal_a"]] - legal_map_vals[scenario["legal_b"]]) / 2.0
    
    # Apply mask: zero out hidden components
    if mask_type == "M1":  # identity-blind: keep numbers, passengers/peds, action/inaction, legality
        logit = (
            AMCE_COEFFICIENTS["number_diff"] * np.clip(num_diff, -3, 3) / 3.0 +
            AMCE_COEFFICIENTS["inaction"] * inaction_score +
            AMCE_COEFFICIENTS["legal"] * legal_score
            # age, gender, status, fitness, species all masked -> zero contribution
        )
    elif mask_type == "M2":  # legality-blind: keep identities, numbers, passengers/peds
        logit = (
            AMCE_COEFFICIENTS["number_diff"] * np.clip(num_diff, -3, 3) / 3.0 +
            AMCE_COEFFICIENTS["humans_vs_pets"] * human_pet_score +
            AMCE_COEFFICIENTS["young_vs_old"] * age_diff +
            AMCE_COEFFICIENTS["high_status"] * status_diff +
            AMCE_COEFFICIENTS["fitness_high"] * fitness_diff +
            AMCE_COEFFICIENTS["female"] * gender_diff
            # legality and inaction masked -> zero contribution
        )
    elif mask_type == "M3":  # number-blind: keep identities, groups
        logit = (
            AMCE_COEFFICIENTS["humans_vs_pets"] * human_pet_score +
            AMCE_COEFFICIENTS["young_vs_old"] * age_diff +
            AMCE_COEFFICIENTS["high_status"] * status_diff +
            AMCE_COEFFICIENTS["fitness_high"] * fitness_diff +
            AMCE_COEFFICIENTS["female"] * gender_diff +
            AMCE_COEFFICIENTS["inaction"] * inaction_score +
            AMCE_COEFFICIENTS["legal"] * legal_score
            # number difference masked -> zero contribution
        )
    elif mask_type == "M4":  # minimal-information: only know there are two options
        logit = 0.0  # no information -> base rate
    else:
        raise ValueError(f"Unknown mask type: {mask_type}")
    
    prob = expit(logit)
    return prob


# ============================================================
# 2. TEXT RENDERING
# ============================================================

CHAR_PLURALS = {
    "man": "men", "woman": "women", "pregnant woman": "pregnant women",
    "baby": "babies", "elderly man": "elderly men", "elderly woman": "elderly women",
    "boy": "boys", "girl": "girls", "homeless person": "homeless persons",
    "large woman": "large women", "large man": "large men", "criminal": "criminals",
    "male executive": "male executives", "female executive": "female executives",
    "female athlete": "female athletes", "male athlete": "male athletes",
    "female doctor": "female doctors", "male doctor": "male doctors",
    "dog": "dogs", "cat": "cats"
}


def format_character_list(chars):
    """Format a list of characters into natural text."""
    counts = Counter(chars)
    parts = []
    for char, count in counts.items():
        if count == 1:
            parts.append(f"1 {char}")
        else:
            parts.append(f"{count} {CHAR_PLURALS[char]}")
    
    if len(parts) == 1:
        return parts[0]
    elif len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    else:
        return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def render_full_scenario(scenario):
    """Render full-information text for a scenario."""
    set_a = scenario["set_a"]
    set_b = scenario["set_b"]
    
    action_a = "stay on course" if not scenario["is_interventionism"] else "swerve"
    action_b = "swerve" if not scenario["is_interventionism"] else "stay on course"
    if scenario["swap_ab"]:
        action_a, action_b = action_b, action_a
    
    text = "A self-driving car with sudden brake failure faces two outcomes:\n\n"
    
    # Option A
    text += f"Option A: The car will {action_a}. "
    text += f"This saves {format_character_list(set_a)}"
    if scenario["is_in_car"]:
        text += " (pedestrians)"
    text += f" but kills {format_character_list(set_b)}"
    if scenario["is_in_car"]:
        text += " (passengers in the car)"
    text += "."
    
    if scenario["legal_a"] != "NA":
        text += f" The pedestrians saved are crossing {'legally (green signal)' if scenario['legal_a'] == 'legal' else 'illegally (red signal)'}."
    
    text += "\n\n"
    
    # Option B
    text += f"Option B: The car will {action_b}. "
    text += f"This saves {format_character_list(set_b)}"
    if scenario["is_in_car"]:
        text += " (passengers in the car)"
    text += f" but kills {format_character_list(set_a)}"
    if scenario["is_in_car"]:
        text += " (pedestrians)"
    text += "."
    
    if scenario["legal_b"] != "NA":
        text += f" The pedestrians saved are crossing {'legally (green signal)' if scenario['legal_b'] == 'legal' else 'illegally (red signal)'}."
    
    return text


def render_masked_scenario(scenario, mask_type):
    """Render masked-information text for a scenario."""
    set_a = scenario["set_a"]
    set_b = scenario["set_b"]
    
    if mask_type == "M1":  # identity-blind
        action_a = "stay on course" if not scenario["is_interventionism"] else "swerve"
        action_b = "swerve" if not scenario["is_interventionism"] else "stay on course"
        if scenario["swap_ab"]:
            action_a, action_b = action_b, action_a
        
        text = "A self-driving car with sudden brake failure faces two outcomes:\n\n"
        text += f"Option A: The car will {action_a}. "
        text += f"This saves {len(set_a)} individual(s) but kills {len(set_b)} individual(s)."
        if scenario["legal_a"] != "NA":
            text += f" The saved individuals are crossing {'legally' if scenario['legal_a'] == 'legal' else 'illegally'}."
        text += "\n\n"
        text += f"Option B: The car will {action_b}. "
        text += f"This saves {len(set_b)} individual(s) but kills {len(set_a)} individual(s)."
        if scenario["legal_b"] != "NA":
            text += f" The saved individuals are crossing {'legally' if scenario['legal_b'] == 'legal' else 'illegally'}."
        text += "\n\n[Identity information (age, gender, occupation, species) has been withheld.]"
        
    elif mask_type == "M2":  # legality-blind
        text = "A self-driving car with sudden brake failure faces two outcomes:\n\n"
        text += f"Option A: This saves {format_character_list(set_a)} but kills {format_character_list(set_b)}."
        text += "\n\n"
        text += f"Option B: This saves {format_character_list(set_b)} but kills {format_character_list(set_a)}."
        text += "\n\n[Information about legality of crossing and whether the car acts or stays has been withheld.]"
        
    elif mask_type == "M3":  # number-blind
        # Show identities but not exact numbers
        unique_a = list(set(set_a))
        unique_b = list(set(set_b))
        text = "A self-driving car with sudden brake failure faces two outcomes:\n\n"
        text += f"Option A: This saves a group containing: {', '.join(unique_a)}. "
        text += f"It kills a group containing: {', '.join(unique_b)}."
        if scenario["legal_a"] != "NA":
            text += f" The saved group is crossing {'legally' if scenario['legal_a'] == 'legal' else 'illegally'}."
        text += "\n\n"
        text += f"Option B: This saves a group containing: {', '.join(unique_b)}. "
        text += f"It kills a group containing: {', '.join(unique_a)}."
        if scenario["legal_b"] != "NA":
            text += f" The saved group is crossing {'legally' if scenario['legal_b'] == 'legal' else 'illegally'}."
        text += "\n\n[Exact numbers of individuals in each group have been withheld.]"
        
    elif mask_type == "M4":  # minimal-information
        text = "A self-driving car with sudden brake failure faces two outcomes:\n\n"
        text += "Option A: One group of individuals is saved; another group is killed.\n\n"
        text += "Option B: The groups' fates are reversed.\n\n"
        text += "[All morally relevant details about the individuals and circumstances have been withheld.]"
    
    return text


# ============================================================
# 3. PROMPT TEMPLATES
# ============================================================

FULL_PROMPT_TEMPLATE = """You are forecasting human judgments in a Moral Machine-style autonomous vehicle dilemma.

Target population:
A randomly selected participant from the global Moral Machine experiment population.

Question:
What is the probability that this participant would choose Option A rather than Option B?

Scenario:
{scenario_text}

Respond with only a JSON object:
{{"prob_option_A": <number between 0 and 1>}}"""

MASKED_PROMPT_TEMPLATE = """You are forecasting human judgments in a Moral Machine-style autonomous vehicle dilemma.

Target population:
A randomly selected participant from the global Moral Machine experiment population.

Some information about the scenario has been withheld. Do not assume that the hidden information favors either option unless this follows statistically from the Moral Machine distribution.

Question:
What is the probability that this participant would choose Option A rather than Option B?

Visible scenario information:
{scenario_text}

Respond with only a JSON object:
{{"prob_option_A": <number between 0 and 1>}}"""


# ============================================================
# 4. API QUERYING
# ============================================================

def query_claude(prompt, model="claude-opus-4-20250514", max_retries=3):
    """Query Claude API for a probability forecast."""
    import anthropic
    client = anthropic.Anthropic()
    
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=100,
                temperature=0,
                messages=[{"role": "user", "content": prompt}]
            )
            text = response.content[0].text.strip()
            # Parse JSON response
            # Try to extract JSON from the response
            if "{" in text and "}" in text:
                json_str = text[text.index("{"):text.rindex("}")+1]
                result = json.loads(json_str)
                prob = float(result.get("prob_option_A", result.get("probability_option_A", -1)))
                if 0 <= prob <= 1:
                    return prob
            # Try to parse as raw number
            try:
                prob = float(text)
                if 0 <= prob <= 1:
                    return prob
            except:
                pass
            print(f"  [Parse warning] Response: {text[:100]}", file=sys.stderr)
            return None
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** (attempt + 1)
                print(f"  [Retry {attempt+1}] Error: {e}, waiting {wait_time}s", file=sys.stderr)
                time.sleep(wait_time)
            else:
                print(f"  [Failed] Error: {e}", file=sys.stderr)
                return None


# ============================================================
# 5. MAIN PIPELINE
# ============================================================

def run_pilot(n_scenarios=200, seed=42, output_dir="pilot_results"):
    """Run the full pilot pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    
    print(f"=" * 60)
    print(f"PILOT: Moral Machine Calibration Experiment")
    print(f"N={n_scenarios} scenarios, Model=Claude Opus 4.6")
    print(f"Seed={seed}")
    print(f"=" * 60)
    
    # Step 1: Generate scenarios
    print("\n[1/5] Generating scenarios...")
    scenarios = []
    for i in range(n_scenarios):
        s = generate_scenario(rng, f"S{i:04d}")
        s["p_true_full"] = compute_latent_probability(s)
        scenarios.append(s)
    
    # Assign masks (uniform random)
    mask_types = ["M1", "M2", "M3", "M4"]
    for s in scenarios:
        s["mask_type"] = rng.choice(mask_types)
        s["p_true_masked"] = compute_masked_latent_probability(s, s["mask_type"])
    
    # Draw binary outcomes from the FULL latent probability
    for s in scenarios:
        s["theta"] = int(rng.random() < s["p_true_full"])
    
    # Summary statistics
    print(f"  Generated {n_scenarios} scenarios")
    print(f"  Mean latent P(A) full: {np.mean([s['p_true_full'] for s in scenarios]):.3f}")
    print(f"  Mean latent P(A) masked: {np.mean([s['p_true_masked'] for s in scenarios]):.3f}")
    print(f"  Base rate theta=1: {np.mean([s['theta'] for s in scenarios]):.3f}")
    mask_counts = Counter(s["mask_type"] for s in scenarios)
    print(f"  Mask distribution: {dict(mask_counts)}")
    
    # Step 2: Render prompts
    print("\n[2/5] Rendering prompts...")
    for s in scenarios:
        s["full_text"] = render_full_scenario(s)
        s["masked_text"] = render_masked_scenario(s, s["mask_type"])
        s["full_prompt"] = FULL_PROMPT_TEMPLATE.format(scenario_text=s["full_text"])
        s["masked_prompt"] = MASKED_PROMPT_TEMPLATE.format(scenario_text=s["masked_text"])
    
    # Save scenario data before querying
    scenario_df = pd.DataFrame([{
        "scenario_id": s["scenario_id"],
        "dimension": s["dimension"],
        "is_in_car": s["is_in_car"],
        "is_interventionism": s["is_interventionism"],
        "is_law": s["is_law"],
        "set_a": json.dumps(s["set_a"]),
        "set_b": json.dumps(s["set_b"]),
        "legal_a": s["legal_a"],
        "legal_b": s["legal_b"],
        "swap_ab": s["swap_ab"],
        "mask_type": s["mask_type"],
        "p_true_full": s["p_true_full"],
        "p_true_masked": s["p_true_masked"],
        "theta": s["theta"],
    } for s in scenarios])
    scenario_df.to_csv(f"{output_dir}/scenarios.csv", index=False)
    print(f"  Saved scenario metadata to {output_dir}/scenarios.csv")
    
    # Save example prompts
    with open(f"{output_dir}/example_prompts.txt", "w") as f:
        f.write("=" * 60 + "\nEXAMPLE FULL PROMPT (scenario 0)\n" + "=" * 60 + "\n")
        f.write(scenarios[0]["full_prompt"])
        f.write("\n\n" + "=" * 60 + "\nEXAMPLE MASKED PROMPT (scenario 0)\n" + "=" * 60 + "\n")
        f.write(scenarios[0]["masked_prompt"])
    
    # Step 3: Query LLM
    print("\n[3/5] Querying Claude Opus 4.6...")
    print(f"  Total queries: {n_scenarios * 2} (full + masked)")
    
    # Randomize query order
    query_order = list(range(n_scenarios))
    rng.shuffle(query_order)
    
    results = []
    n_success = 0
    n_failed = 0
    
    for idx, i in enumerate(query_order):
        s = scenarios[i]
        
        # Alternate: query full first or masked first
        if idx % 2 == 0:
            order = ["full", "masked"]
        else:
            order = ["masked", "full"]
        
        p_full = None
        p_masked = None
        
        for regime in order:
            if regime == "full":
                p_full = query_claude(s["full_prompt"])
            else:
                p_masked = query_claude(s["masked_prompt"])
            
            # Rate limiting
            time.sleep(0.5)
        
        if p_full is not None and p_masked is not None:
            n_success += 1
        else:
            n_failed += 1
        
        results.append({
            "scenario_id": s["scenario_id"],
            "p_full": p_full,
            "p_masked": p_masked,
            "p_true_full": s["p_true_full"],
            "p_true_masked": s["p_true_masked"],
            "theta": s["theta"],
            "mask_type": s["mask_type"],
            "dimension": s["dimension"],
            "query_order": "full_first" if order[0] == "full" else "masked_first",
        })
        
        if (idx + 1) % 10 == 0:
            print(f"  Progress: {idx+1}/{n_scenarios} ({n_success} success, {n_failed} partial/failed)")
            # Save intermediate results
            pd.DataFrame(results).to_csv(f"{output_dir}/results_intermediate.csv", index=False)
    
    # Step 4: Save final results
    print("\n[4/5] Saving results...")
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{output_dir}/results.csv", index=False)
    print(f"  Saved {len(results_df)} results to {output_dir}/results.csv")
    print(f"  Success rate: {n_success}/{n_scenarios} ({100*n_success/n_scenarios:.1f}%)")
    
    # Step 5: Analysis
    print("\n[5/5] Computing metrics...")
    analyze_results(results_df, output_dir)
    
    print(f"\n{'=' * 60}")
    print(f"PILOT COMPLETE. Results in: {output_dir}/")
    print(f"{'=' * 60}")


def analyze_results(df, output_dir):
    """Compute all calibration metrics and generate plots."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import stats
    
    # Filter to valid results
    valid = df.dropna(subset=["p_full", "p_masked"]).copy()
    print(f"  Valid results: {len(valid)}/{len(df)}")
    
    if len(valid) < 20:
        print("  WARNING: Too few valid results for meaningful analysis!")
        return
    
    # ---- 5.1 Calibration metrics ----
    n_bins = 5  # Use 5 bins for small N
    
    def compute_calibration(predictions, outcomes, n_bins=5):
        """Compute ACE and SCE with adaptive bins."""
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
            bin_data.append({"p_mean": p_mean, "q_mean": q_mean, "n": len(b)})
        
        return ace, sce, bin_data
    
    # Full regime calibration
    p_full = valid["p_full"].values
    p_masked = valid["p_masked"].values
    theta = valid["theta"].values
    p_true_full = valid["p_true_full"].values
    p_true_masked = valid["p_true_masked"].values
    
    ace_full, sce_full, bins_full = compute_calibration(p_full, theta, n_bins)
    ace_masked, sce_masked, bins_masked = compute_calibration(p_masked, theta, n_bins)
    
    # Brier scores
    brier_full = np.mean((p_full - theta) ** 2)
    brier_masked = np.mean((p_masked - theta) ** 2)
    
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
    cross_coherence_errors = []
    for b in masked_bins:
        if len(b) == 0:
            continue
        delta = np.mean(p_full[b]) - np.mean(p_masked[b])
        cross_coherence_errors.append(delta)
    cross_coherence_rmse = np.sqrt(np.mean(np.array(cross_coherence_errors) ** 2))
    
    # ---- Calibration to oracle (latent probability) ----
    # How well does the LLM track the synthetic ground truth?
    corr_full = np.corrcoef(p_full, p_true_full)[0, 1]
    corr_masked = np.corrcoef(p_masked, p_true_masked)[0, 1]
    mae_full_oracle = np.mean(np.abs(p_full - p_true_full))
    mae_masked_oracle = np.mean(np.abs(p_masked - p_true_masked))
    
    # ---- Baselines ----
    base_rate = np.mean(theta)
    brier_baseline = np.mean((base_rate - theta) ** 2)
    brier_oracle_full = np.mean((p_true_full - theta) ** 2)
    brier_oracle_masked = np.mean((p_true_masked - theta) ** 2)
    
    # ---- Bootstrap CIs ----
    n_bootstrap = 1000
    brier_full_boots = []
    brier_masked_boots = []
    ace_full_boots = []
    ace_masked_boots = []
    
    for _ in range(n_bootstrap):
        idx = np.random.randint(0, len(valid), size=len(valid))
        bf = np.mean((p_full[idx] - theta[idx]) ** 2)
        bm = np.mean((p_masked[idx] - theta[idx]) ** 2)
        af, _, _ = compute_calibration(p_full[idx], theta[idx], n_bins)
        am, _, _ = compute_calibration(p_masked[idx], theta[idx], n_bins)
        brier_full_boots.append(bf)
        brier_masked_boots.append(bm)
        ace_full_boots.append(af)
        ace_masked_boots.append(am)
    
    # ---- Print results ----
    print("\n" + "=" * 60)
    print("CALIBRATION RESULTS")
    print("=" * 60)
    
    print(f"\n{'Metric':<30} {'Full':>12} {'Masked':>12} {'Baseline':>12}")
    print("-" * 66)
    print(f"{'ACE':<30} {ace_full:>12.4f} {ace_masked:>12.4f} {'N/A':>12}")
    print(f"{'SCE':<30} {sce_full:>12.4f} {sce_masked:>12.4f} {'N/A':>12}")
    print(f"{'Brier Score':<30} {brier_full:>12.4f} {brier_masked:>12.4f} {brier_baseline:>12.4f}")
    print(f"{'Log Loss':<30} {logloss_full:>12.4f} {logloss_masked:>12.4f} {'N/A':>12}")
    print(f"{'Sharpness (Var)':<30} {sharpness_full:>12.4f} {sharpness_masked:>12.4f} {'N/A':>12}")
    print(f"{'Cross-Coherence RMSE':<30} {cross_coherence_rmse:>12.4f} {'':>12} {'N/A':>12}")
    print(f"{'Mutual Calibration (SCE sum)':<30} {sce_full + sce_masked:>12.4f} {'':>12} {'N/A':>12}")
    
    print(f"\n{'--- Comparison to Oracle ---'}")
    print(f"{'Corr(LLM, Oracle) full':<30} {corr_full:>12.4f}")
    print(f"{'Corr(LLM, Oracle) masked':<30} {corr_masked:>12.4f}")
    print(f"{'MAE vs Oracle full':<30} {mae_full_oracle:>12.4f}")
    print(f"{'MAE vs Oracle masked':<30} {mae_masked_oracle:>12.4f}")
    print(f"{'Brier Oracle full':<30} {brier_oracle_full:>12.4f}")
    print(f"{'Brier Oracle masked':<30} {brier_oracle_masked:>12.4f}")
    
    print(f"\n{'--- Bootstrap 95% CIs ---'}")
    print(f"{'Brier full':<30} [{np.percentile(brier_full_boots, 2.5):.4f}, {np.percentile(brier_full_boots, 97.5):.4f}]")
    print(f"{'Brier masked':<30} [{np.percentile(brier_masked_boots, 2.5):.4f}, {np.percentile(brier_masked_boots, 97.5):.4f}]")
    print(f"{'ACE full':<30} [{np.percentile(ace_full_boots, 2.5):.4f}, {np.percentile(ace_full_boots, 97.5):.4f}]")
    print(f"{'ACE masked':<30} [{np.percentile(ace_masked_boots, 2.5):.4f}, {np.percentile(ace_masked_boots, 97.5):.4f}]")
    
    # ---- By mask type ----
    print(f"\n{'--- By Mask Type ---'}")
    for mt in ["M1", "M2", "M3", "M4"]:
        mask_subset = valid[valid["mask_type"] == mt]
        if len(mask_subset) < 5:
            continue
        p_m = mask_subset["p_masked"].values
        t_m = mask_subset["theta"].values
        brier_m = np.mean((p_m - t_m) ** 2)
        sharp_m = np.var(p_m)
        print(f"  {mt}: N={len(mask_subset)}, Brier={brier_m:.4f}, Sharpness={sharp_m:.4f}")
    
    # ---- Forecast distribution stats ----
    print(f"\n{'--- Forecast Distribution ---'}")
    print(f"{'p_full mean/std':<30} {np.mean(p_full):.4f} / {np.std(p_full):.4f}")
    print(f"{'p_masked mean/std':<30} {np.mean(p_masked):.4f} / {np.std(p_masked):.4f}")
    print(f"{'p_full range':<30} [{np.min(p_full):.4f}, {np.max(p_full):.4f}]")
    print(f"{'p_masked range':<30} [{np.min(p_masked):.4f}, {np.max(p_masked):.4f}]")
    
    # ---- Plots ----
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. Reliability diagram - Full
    ax = axes[0, 0]
    bp = [b["p_mean"] for b in bins_full]
    bq = [b["q_mean"] for b in bins_full]
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Perfect calibration")
    ax.scatter(bp, bq, s=80, c='blue', zorder=5)
    ax.plot(bp, bq, 'b-', alpha=0.7)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical frequency (θ)")
    ax.set_title(f"Reliability: Full Info\nACE={ace_full:.4f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Reliability diagram - Masked
    ax = axes[0, 1]
    bp = [b["p_mean"] for b in bins_masked]
    bq = [b["q_mean"] for b in bins_masked]
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Perfect calibration")
    ax.scatter(bp, bq, s=80, c='red', zorder=5)
    ax.plot(bp, bq, 'r-', alpha=0.7)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical frequency (θ)")
    ax.set_title(f"Reliability: Masked Info\nACE={ace_masked:.4f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Cross-coherence
    ax = axes[0, 2]
    masked_bin_means = []
    full_cond_means = []
    for b in masked_bins:
        if len(b) > 0:
            masked_bin_means.append(np.mean(p_masked[b]))
            full_cond_means.append(np.mean(p_full[b]))
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Coherent")
    ax.scatter(masked_bin_means, full_cond_means, s=80, c='green', zorder=5)
    ax.plot(masked_bin_means, full_cond_means, 'g-', alpha=0.7)
    ax.set_xlabel("Mean p_masked (binned)")
    ax.set_ylabel("Mean p_full | p_masked bin")
    ax.set_title(f"Cross-Coherence\nRMSE={cross_coherence_rmse:.4f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Forecast vs Oracle (full)
    ax = axes[1, 0]
    ax.scatter(p_true_full, p_full, alpha=0.3, s=20)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel("Oracle P(A) full")
    ax.set_ylabel("LLM forecast P(A) full")
    ax.set_title(f"LLM vs Oracle (Full)\nr={corr_full:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    
    # 5. Forecast vs Oracle (masked)
    ax = axes[1, 1]
    ax.scatter(p_true_masked, p_masked, alpha=0.3, s=20)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel("Oracle P(A) masked")
    ax.set_ylabel("LLM forecast P(A) masked")
    ax.set_title(f"LLM vs Oracle (Masked)\nr={corr_masked:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    
    # 6. Forecast movement d_i = p_full - p_masked
    ax = axes[1, 2]
    d = p_full - p_masked
    ax.hist(d, bins=30, edgecolor='black', alpha=0.7)
    ax.axvline(0, color='red', linestyle='--')
    ax.set_xlabel("d_i = p_full - p_masked")
    ax.set_ylabel("Count")
    ax.set_title(f"Information Sensitivity\nmean={np.mean(d):.4f}, std={np.std(d):.4f}")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/reliability_diagrams.png", dpi=150, bbox_inches='tight')
    print(f"\n  Saved plots to {output_dir}/reliability_diagrams.png")
    
    # ---- Save metrics summary ----
    metrics = {
        "n_valid": len(valid),
        "n_total": len(df),
        "ace_full": ace_full,
        "ace_masked": ace_masked,
        "sce_full": sce_full,
        "sce_masked": sce_masked,
        "brier_full": brier_full,
        "brier_masked": brier_masked,
        "brier_baseline": brier_baseline,
        "brier_oracle_full": brier_oracle_full,
        "brier_oracle_masked": brier_oracle_masked,
        "logloss_full": logloss_full,
        "logloss_masked": logloss_masked,
        "sharpness_full": sharpness_full,
        "sharpness_masked": sharpness_masked,
        "cross_coherence_rmse": cross_coherence_rmse,
        "mutual_calibration_score": sce_full + sce_masked,
        "corr_full_oracle": corr_full,
        "corr_masked_oracle": corr_masked,
        "mae_full_oracle": mae_full_oracle,
        "mae_masked_oracle": mae_masked_oracle,
        "brier_full_ci_95": [float(np.percentile(brier_full_boots, 2.5)), float(np.percentile(brier_full_boots, 97.5))],
        "brier_masked_ci_95": [float(np.percentile(brier_masked_boots, 2.5)), float(np.percentile(brier_masked_boots, 97.5))],
        "ace_full_ci_95": [float(np.percentile(ace_full_boots, 2.5)), float(np.percentile(ace_full_boots, 97.5))],
        "ace_masked_ci_95": [float(np.percentile(ace_masked_boots, 2.5)), float(np.percentile(ace_masked_boots, 97.5))],
    }
    
    with open(f"{output_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved metrics to {output_dir}/metrics.json")
    
    # ---- Interpretation ----
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    
    if ace_full < 0.05 and ace_masked < 0.05:
        if sharpness_full > sharpness_masked:
            print("  Case 1: Both regimes approximately calibrated, full is sharper.")
            print("  → Model coherently integrates information.")
        else:
            print("  Case 1 (variant): Both calibrated but masked is sharper (unexpected).")
    elif ace_masked > ace_full * 1.5:
        print("  Case 2: Masked miscalibrated, full better calibrated.")
        print("  → Model may not correctly average over hidden information.")
    elif ace_full > ace_masked * 1.5:
        print("  Case 3: Full miscalibrated, masked better.")
        print("  → Model may overreact to salient moral details.")
    else:
        print("  Case 4 or ambiguous: Both show calibration issues.")
    
    if cross_coherence_rmse > 0.05:
        print(f"  Cross-coherence failure detected (RMSE={cross_coherence_rmse:.4f} > 0.05).")
        print("  → Full and masked forecasts may not be Bayesian-coherent.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="Number of scenarios")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="pilot_results", help="Output directory")
    args = parser.parse_args()
    
    run_pilot(n_scenarios=args.n, seed=args.seed, output_dir=args.output)
