# tests/test_pipeline.py
import joblib
import pandas as pd
import os


def test_predict_proba_range():
    assert os.path.exists(
        "models/final_pipeline.joblib"
    ), "Model not trained. Run train_model.py first."
    pipe = joblib.load("models/final_pipeline.joblib")
    sample = pd.DataFrame(
        [
            {
                "age": 25,
                "past_convictions_count": 1,
                "days_since_release": 100,
                "compliance_rate": 0.9,
                "social_support_score": 70,
                "housing_stability_score": 80,
                "previous_rehab_programs": 0,
                "psychometric_risk_score": 40,
                "gender": "male",
                "ethnicity": "white",
                "most_serious_offence_type": "non-violent",
                "education_level": "secondary",
                "employment_status": "employed",
                "substance_abuse_flag": 0,
                "mental_health_flag": 0,
                "release_recency_bucket": "1m-1y",
                "high_past_convictions": 0,
                "age_x_compliance": 25 * 0.9,
            }
        ]
    )
    probs = pipe.predict_proba(sample)
    assert probs.shape[1] == 2
    assert 0.0 <= probs[0, 1] <= 1.0
