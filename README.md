# Telco Campaign Intelligence

AI-powered customer segmentation and campaign personalization for telecom.

## What this is

A portfolio project building toward an end-to-end AI system that closes the loop
between segmentation and call-center execution at telecom operators. Uses public
data (IBM Telco Churn dataset) plus LLM-generated synthetic interaction layers.

Built on Google Cloud (Vertex AI, BigQuery, Pub/Sub, Cloud Logging, Dataflow)
using Gemini 2.5 Flash and Pydantic for structured output.

## Status

🚧 In progress — Day 1 of 13-week build.

- [x] **Day 1** — Setup, first LLM call, archetype classification on Vertex AI
- [ ] **Day 2** — Structured output with Pydantic, build DT-style export table
- [ ] **Day 3** — Generate synthetic interaction history for 200 customers
- [ ] **Day 4** — LLM enrichment layer with Pydantic schemas, land in BigQuery
- [ ] **Day 5** — Pub/Sub + campaign generation backbone
- [ ] **Day 6** — The Campaign Manager Agent (no framework, plain tool-use loop)
- [ ] **Day 7** — Documentation, architecture diagram, traces

## Setup

```bash
# Create venv
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install google-genai pandas pydantic python-dotenv google-cloud-bigquery

# Authenticate to GCP
gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT

# Get the dataset
# Download from https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Place at data/telco_churn.csv
```

## Run

```bash
python hello_telco.py
```

## Data & IP statement

All data in this project is **synthetic or public**. The customer master is
derived from the IBM Telco Customer Churn dataset (Kaggle, public). Customer
interactions, product documents, and call outcomes are LLM-generated for
portfolio purposes. The segmentation column shapes mirror common European
telco patterns described in publicly available industry analysis;
**no proprietary logic, business rules, or data from any operator is used.**
