# Resume Intelligence LLM — Domain-Specific Recruitment Automation Platform

**Primary Model:** `Qwen/Qwen2.5-1.5B-Instruct` / `Qwen2.5-3B-Instruct`

---

## Executive Summary

This repository contains an end-to-end domain-specific Large Language Model (LLM) prototype of **Resume Intelligence Platform**. The system replaces commercial pay-per-token APIs (GPT-4 Mini) with a fine-tuned, self-hostable open-source model optimized for structured resume parsing, zero-hallucination factual extraction, and low-latency inference.

---

## System Architecture

The pipeline processes unstructured candidate resumes through the following sequence:

1. **Input Interface:** Accepts raw text or OCR/PDF transcripts via a web UI or REST API.
2. **API Backend:** FastAPI processes requests, validates schemas via Pydantic, and routes text to the model engine.
3. **Inference Engine:** Runs fine-tuned Qwen2.5 via quantized local/cloud execution or deterministically falls back when offline.
4. **JSON Extractor & Normalizer:** Regex and brace-matching parser extracts valid JSON and formats candidate profile metrics.
5. **Evaluation Suite:** Evaluates extraction precision, schema recall, F1 scores, JSON syntax validity, and hallucination grounding against raw input.
6. **Visual Frontend:** Streamlit web UI displays metric cards, skill badges, raw JSON schema, and payload logs.

---

## Project Structure

```
resume-intelligence-llm/
├── docs/
│   └── research_report.md          # Part 1: Model Selection & Research Report
├── data/
│   ├── resume_dataset.json         # Part 2: 50 Seed Instruction Examples
│   ├── scaled_resume_dataset.json  # 200 Scaled Synthetic Examples
│   └── scale_dataset.py            # Dataset Augmentation Engine
├── notebooks/
│   └── fine_tuning.ipynb           # Part 3: Google Colab QLoRA Fine-Tuning Notebook
├── src/
│   ├── __init__.py
│   ├── config.py                   # Pydantic Settings & Environment Variables
│   ├── app.py                      # Part 5: FastAPI Production Server
│   ├── evaluator.py                # Part 4: Evaluation & Hallucination Metrics
│   └── utils.py                    # JSON Cleaning & Schema Extractor
├── tests/
│   ├── __init__.py
│   ├── test_api.py                 # API Endpoint Test Suite
│   └── test_evaluator.py           # Evaluator Metric Unit Tests
├── ui.py                           # Streamlit Interactive Web Dashboard
├── Dockerfile                      # Multi-Stage Production Container Setup
├── requirements.txt                # Python Dependencies
└── README.md                       # Project Documentation

```

---

## Quick Start Guide

### 1. Environment Setup

Create and activate a Python 3.10+ virtual environment:

```bash
python -m venv venv
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt

```

### 2. Run the FastAPI Backend Server

Start the local API backend:

```bash
uvicorn src.app:app --reload --host 127.0.0.1 --port 8000

```

Interactive OpenAPI documentation is available at:

* **Swagger UI:** `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`
* **ReDoc:** `[http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)`

### 3. Launch the Streamlit Interactive UI

Open a second terminal window and start the visual dashboard:

```bash
streamlit run ui.py

```

Access the frontend dashboard at `http://localhost:8501`.

---

## Key Features & Workflows

### Part 1: Model Research & Selection

* Selected **Qwen2.5-1.5B/3B-Instruct** over Llama 3.2, Gemma 2, Phi-3.5, and Mistral 7B.
* Justified based on parameter efficiency, 128k context length, Apache 2.0 commercial licensing, and high precision in structured JSON output generation.
* Detailed analysis documented in `docs/research_report.md`.

### Part 2: Dataset Creation & Synthetic Scaling

* **Seed Dataset:** 50 hand-crafted instruction examples (`data/resume_dataset.json`) covering clean layouts, missing fields, messy OCR text, and field order permutations.
* **Scaling Pipeline:** Programmatically augments seed data into 200+ examples:

```bash
python data/scale_dataset.py --input data/resume_dataset.json --output data/scaled_resume_dataset.json --target-size 200

```

### Part 3: QLoRA Fine-Tuning

* Executed on Google Colab T4 GPU using Unsloth + Hugging Face PEFT/TRL.
* Hyperparameters: 4-bit NF4 quantization, LoRA rank $r=16, \alpha=32$, target projections (`q_proj`, `v_proj`, `k_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
* **Training Results:** Achieved **90.74% Mean Token Accuracy** and validation loss of **0.460** over 2 epochs.
* Complete training code and before/after generation comparisons are in `notebooks/fine_tuning.ipynb`.

### Part 4: Automated Evaluation Framework

Quantitative evaluation suite (`src/evaluator.py`) measuring output quality:

* **JSON Syntax Validity Score:** Percentage of syntactically valid JSON outputs.
* **Schema Precision, Recall & F1:** Field-level verification of candidate metadata.
* **Hallucination Detection:** Fuzzy string matching (`RapidFuzz`) against raw source text to detect fabricated values.
* **Regression Testing:** Automated assertions preventing degradation during model retraining.

Run evaluation unit tests:

```bash
pytest -v

```

### Part 5: Production Backend Engineering

* FastAPI REST API with `/health` and `/parse-resume` endpoints.
* Pydantic request/response schema validation and environment configuration (`src/config.py`).
* Multi-stage `Dockerfile` deployment support.

---

## Configuration Settings

Environment settings are managed via Pydantic Settings in `src/config.py` and can be overridden in a `.env` file:

| Environment Variable | Default Value | Description |
| --- | --- | --- |
| `MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` | Base model repository ID |
| `ENABLE_LOCAL_INFERENCE` | `false` | Enable/disable local CPU model loading |
| `QUANTIZATION` | `4bit` | Model quantization mode (`4bit`, `8bit`, or `none`) |
| `API_HOST` | `0.0.0.0` | API server binding address |
| `API_PORT` | `8000` | API server port |
| `HALLUCINATION_FUZZY_THRESHOLD` | `80.0` | Minimum fuzzy score for source grounding |

---

## API Documentation

### `GET /health`

Returns system health and service status.

**Response:**

```json
{
  "status": "ok",
  "service": "Resume Intelligence LLM",
  "version": "0.1.0"
}

```

### `POST /parse-resume`

Extracts structured JSON fields from raw resume text.

**Request Body:**

```json
{
  "raw_text": "Alex Rivera\nEmail: arivera@cloudops.io\nPhone: +1 305-555-0144\nLocation: Miami, Florida\nRole: Lead DevOps Engineer\nSkills: Kubernetes, Docker, Terraform, AWS, Python"
}

```

**Response Body:**

```json
{
  "status": "success",
  "engine": "mock",
  "data": {
    "candidate_name": "Alex Rivera",
    "email": "arivera@cloudops.io",
    "phone": "+1 305-555-0144",
    "location": "Miami, Florida",
    "skills": ["Kubernetes", "Docker", "Terraform", "AWS", "Python"]
  }
}

```

---

## Docker Deployment

Build and run the container locally:

```bash
docker build -t resume-intelligence-llm .
docker run -p 8000:8000 resume-intelligence-llm

```
