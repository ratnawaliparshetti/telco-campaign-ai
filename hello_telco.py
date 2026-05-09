"""
hello_telco.py — Day 1 of the Telco Campaign Intelligence project
                 (Gemini on Vertex AI version)

Loads 5 customers from the IBM Telco Churn dataset and asks Gemini 2.5 Flash
(running on Vertex AI) to classify each one into a value-and-risk archetype,
the way a senior telecom analyst would.

Why Gemini on Vertex AI:
- It's Google's own model, so your GCP trial credit ($300) covers it.
- No third-party marketplace approval needed.
- Same Vertex AI APIs you'll use throughout the project.
- The skills you build (structured outputs, tool use, agents) transfer fully
  to Claude or any other LLM later.

Prerequisites:
    1. GCP project `telco-campaign-ai` with Vertex AI API enabled
    2. `gcloud auth application-default login` has been run
    3. `data/telco_churn.csv` exists (IBM Telco Churn dataset from Kaggle)
    4. `pip install google-genai pandas python-dotenv` has been run

Run:
    python hello_telco.py
"""

import os
import pandas as pd
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables (project ID can be overridden via .env if desired)
load_dotenv()

# ---- Configuration ----
CSV_PATH = "data/telco_churn.csv"
NUM_CUSTOMERS = 5

# GCP project + region. Gemini is available in many regions; us-central1 is
# the most reliable default. For DT-style EU data residency in production,
# you'd use europe-west1 or europe-west4.
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "telco-campaign-ai")
GCP_REGION = os.getenv("GCP_REGION", "us-central1")

# Gemini 2.5 Flash is the current sweet spot: fast, cheap, capable.
# Use "gemini-2.5-pro" for harder reasoning tasks later in the project.
MODEL = "gemini-2.5-flash"

# Five archetypes mirroring typical telco segmentation buckets.
ARCHETYPES = [
    "High-Value Loyalist",       # long tenure, high charges, low churn risk
    "At-Risk Premium",           # high charges, but signals point to leaving
    "Price-Sensitive Stable",    # mid charges, long tenure, low risk
    "New-and-Uncertain",         # short tenure, behaviour not yet established
    "Churn-Likely Budget",       # low charges, short tenure, high churn risk
]


def format_customer_for_llm(row: pd.Series) -> str:
    """
    Convert a row of the IBM Telco Churn dataset into a readable customer
    profile the model can reason about.

    We deliberately omit the actual `Churn` label because we want the model
    to *predict* risk, not see the answer.
    """
    return f"""Customer ID: {row['customerID']}
Tenure: {row['tenure']} months
Contract: {row['Contract']}
Monthly Charges: ${row['MonthlyCharges']}
Total Charges: ${row['TotalCharges']}
Payment Method: {row['PaymentMethod']}
Internet Service: {row['InternetService']}
Phone Service: {row['PhoneService']}
Online Security: {row['OnlineSecurity']}
Tech Support: {row['TechSupport']}
Streaming TV: {row['StreamingTV']}
Streaming Movies: {row['StreamingMovies']}
Paperless Billing: {row['PaperlessBilling']}
Senior Citizen: {'Yes' if row['SeniorCitizen'] == 1 else 'No'}
Partner: {row['Partner']}
Dependents: {row['Dependents']}"""


def build_prompt(customer_profile: str) -> str:
    """
    Build the classification prompt with a clear role, a closed list of
    valid answers, and a strict output format.
    """
    archetypes_block = "\n".join(f"- {a}" for a in ARCHETYPES)

    return f"""You are a senior telecom customer analyst at a large European operator.
Your job is to classify a customer into ONE of the following archetypes based
on their contract profile.

Archetypes:
{archetypes_block}

Customer profile:
{customer_profile}

Respond in this exact format (no extra text before or after):

Archetype: <one of the archetype names above, exactly as written>
Reasoning: <one sentence, max 30 words>
Likely next 90 days: <one sentence describing what you'd watch for>"""


def classify_customer(client: genai.Client, customer_profile: str) -> str:
    """Send one customer profile to Gemini and return the response text."""
    response = client.models.generate_content(
        model=MODEL,
        contents=build_prompt(customer_profile),
        config=types.GenerateContentConfig(
            max_output_tokens=300,
            temperature=0.3,  # Low temp = consistent classifications
        ),
    )
    return response.text


def main():
    # ---- Sanity checks ----
    if not os.path.exists(CSV_PATH):
        raise SystemExit(
            f"Could not find {CSV_PATH}. Download the IBM Telco Churn CSV from\n"
            f"https://www.kaggle.com/datasets/blastchar/telco-customer-churn\n"
            f"and place it at {CSV_PATH}"
        )

    # ---- Load data ----
    df = pd.read_csv(CSV_PATH)

    # The TotalCharges column has empty strings for customers with 0 tenure.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])

    # Pick a deliberately diverse sample so we see different archetypes.
    sample = pd.concat([
        df[df["tenure"] >= 60].head(1),                                    # likely loyalist
        df[df["Contract"] == "Month-to-month"].head(1),                    # likely at-risk
        df[(df["tenure"] < 6) & (df["MonthlyCharges"] > 70)].head(1),      # new + premium
        df.sample(2, random_state=42),                                     # random pair
    ]).head(NUM_CUSTOMERS).reset_index(drop=True)

    print(f"Loaded {len(df)} total customers, classifying {len(sample)} samples")
    print(f"Using model: {MODEL} on Vertex AI ({GCP_REGION})")
    print("=" * 70)

    # ---- Talk to Gemini on Vertex AI ----
    # Authentication is automatic via Application Default Credentials,
    # which you set up with `gcloud auth application-default login`.
    # The vertexai=True flag tells the SDK to use Vertex AI (your GCP billing)
    # instead of the public Gemini API.
    client = genai.Client(
        vertexai=True,
        project=GCP_PROJECT_ID,
        location=GCP_REGION,
    )

    for i, row in sample.iterrows():
        print(f"\n--- Customer {i + 1}: {row['customerID']} ---")
        print(f"Tenure: {row['tenure']}mo | "
              f"Charges: ${row['MonthlyCharges']:.2f}/mo | "
              f"Contract: {row['Contract']}")

        profile = format_customer_for_llm(row)
        result = classify_customer(client, profile)

        print(result)
        print("-" * 70)

    print("\nDone. Day 1 complete.")
    print("\nNext: commit this file, push to GitHub, and start Day 2.")


if __name__ == "__main__":
    main()

