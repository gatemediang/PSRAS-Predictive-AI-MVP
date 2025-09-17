# generate_synthetic_data.py
"""
Generates a synthetic dataset for the Risk Assessment AI App.
THIS DATA IS SYNTHETIC — DO NOT USE FOR REAL DECISIONS.
"""
import uuid
import numpy as np
import pandas as pd
from scipy.stats import poisson

RANDOM_SEED = 42


def generate_data(n=5000, prevalence=0.15, seed=RANDOM_SEED):
    """
    Create synthetic dataframe with n rows.
    prevalence: base prevalence target (approx 0.12-0.20 recommended)
    """
    np.random.seed(seed)

    # IDs (synthetic, no PII)
    ids = [str(uuid.uuid4()) for _ in range(n)]

    # Numeric & categorical draws
    ages = np.clip(
        (np.random.gamma(shape=2.5, scale=8, size=n) + 18).astype(int), 18, 80
    )
    genders = np.random.choice(
        ["male", "female", "nonbinary"], size=n, p=[0.70, 0.28, 0.02]
    )
    ethnicities = np.random.choice(
        ["white", "black", "south_asian", "mixed", "other"],
        size=n,
        p=[0.6, 0.15, 0.10, 0.08, 0.07],
    )
    past_convictions = poisson.rvs(mu=1.2, size=n).clip(0, 20)
    offence_types = np.random.choice(
        ["non-violent", "violent", "sexual", "drugs", "property"],
        size=n,
        p=[0.5, 0.2, 0.02, 0.15, 0.13],
    )
    days_since_release = np.random.randint(0, 3651, size=n)
    compliance_rate = np.clip(np.random.beta(a=2, b=2, size=n), 0.0, 1.0)
    education = np.random.choice(
        ["none", "primary", "secondary", "vocational", "degree"],
        size=n,
        p=[0.05, 0.15, 0.45, 0.2, 0.15],
    )
    employment = np.random.choice(
        ["employed", "unemployed", "student", "disabled", "other"],
        size=n,
        p=[0.45, 0.30, 0.10, 0.08, 0.07],
    )
    substance_flag = np.random.binomial(1, 0.22, size=n)
    mental_health_flag = np.random.binomial(1, 0.25, size=n)
    social_support = np.clip(np.random.normal(loc=60, scale=20, size=n), 0, 100)
    housing_stability = np.clip(np.random.normal(loc=70, scale=25, size=n), 0, 100)
    previous_rehab = np.random.poisson(0.6, size=n).clip(0, 10)
    psychometric = np.clip(
        30
        + 0.8 * past_convictions
        + 0.2 * (100 - social_support)
        + 0.15 * substance_flag * 50
        + np.random.normal(0, 10, size=n),
        0,
        100,
    )

    # Build DataFrame
    df = pd.DataFrame(
        {
            "id": ids,
            "age": ages,
            "gender": genders,
            "ethnicity": ethnicities,
            "past_convictions_count": past_convictions,
            "most_serious_offence_type": offence_types,
            "days_since_release": days_since_release,
            "compliance_rate": np.round(compliance_rate, 3),
            "education_level": education,
            "employment_status": employment,
            "substance_abuse_flag": substance_flag,
            "mental_health_flag": mental_health_flag,
            "social_support_score": np.round(social_support, 1),
            "housing_stability_score": np.round(housing_stability, 1),
            "previous_rehab_programs": previous_rehab,
            "psychometric_risk_score": np.round(psychometric, 1),
        }
    )

    # Create logistic-style probability (explainable combination)
    coef = {
        "intercept": -3.0 + np.log(prevalence / (1 - prevalence)),
        "past_convictions": 0.25,
        "age": -0.01,
        "compliance": -2.0,
        "substance": 1.0,
        "mental_health": 0.6,
        "social_support": -0.02,
        "housing_stability": -0.015,
        "psychometric": 0.02,
    }

    linear = (
        coef["intercept"]
        + coef["past_convictions"] * df["past_convictions_count"]
        + coef["age"] * df["age"]
        + coef["compliance"] * df["compliance_rate"]
        + coef["substance"] * df["substance_abuse_flag"]
        + coef["mental_health"] * df["mental_health_flag"]
        + coef["social_support"] * df["social_support_score"]
        + coef["housing_stability"] * df["housing_stability_score"]
        + coef["psychometric"] * df["psychometric_risk_score"]
    )

    linear = linear + np.random.normal(0, 1.0, size=n)
    probs = 1 / (1 + np.exp(-linear))
    probs = np.clip(probs, 0.0001, 0.9999)
    df["reoffend_prob"] = np.round(probs, 3)
    df["reoffend_12m"] = np.random.binomial(1, probs)

    return df


if __name__ == "__main__":
    df = generate_data(n=5000, prevalence=0.15, seed=RANDOM_SEED)
    df.to_csv("data/risk_dataset.csv", index=False)
    print("Wrote data/risk_dataset.csv with", len(df), "rows")
    print("\nHead (first 10 rows):")
    print(df.head(10).to_string(index=False))
    print("\nClass balance (reoffend_12m):")
    print(df["reoffend_12m"].value_counts(normalize=True))
