# Damage Claim Evidence Review System

This system verifies visual evidence for insurance or support damage claims across **cars**, **laptops**, and **packages**. It determines if the submitted images support, contradict, or lack enough information to assess the claimant's conversation.

---

## 1. System Architecture

The application implements a staged modular pipeline (Strategy B) and an end-to-end VLM pipeline (Strategy A) for performance comparison.

### Pipeline Components (under `code/pipeline/`):
1. **Loader (`loader.py`)**: Ingests claims, user history data, and evidence rules.
2. **Image Validator (`image_validator.py`)**: Deterministically checks if images exist, open, and are not corrupted.
3. **Injection Guard (`injection_guard.py`)**: Deterministically checks user chat transcript for instruction-override or prompt manipulation attempts using regex patterns.
4. **Claim Extractor (`claim_extractor.py`)**: Queries Groq (`llama-3.1-8b-instant`) to extract the claimed part and damage type from the conversation.
5. **VLM Evidence Processor (`vlm_evidence.py`)**: Queries Gemini (`gemini-2.5-flash`) or OpenRouter (`google/gemma-4-31b-it`) to describe visual facts (visible part, damage, severity, confidence, and quality flags) per image. Uses local disk caching to prevent duplicate API calls.
6. **Reconciler (`reconciler.py`)**: Rule engine reconciling text claims, visual facts, evidence standards, and history.
   - **User History Safety Rule**: Claimant history can add risk flags and require manual review, but is strictly prohibited from overriding visual evidence.
7. **Schema & Coercion (`schema.py`)**: Defines output formatting and automatically coerces invalid enums to `unknown`/`none` with logging warnings.

---

## 2. Configuration & Setup

1. **API Keys**: Configure your API keys in the `.env` file at the root:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   OPENROUTER_API_KEY=your_openrouter_api_key
   OPENROUTER_MODEL=google/gemma-4-31b-it (optional)
   ```
2. **Python Environment**: Dependencies can be installed via:
   ```bash
   pip install google-genai groq pydantic python-dotenv pandas diskcache tenacity pillow
   ```

---

## 3. Running the Pipeline

### Verification Run (on the claims dataset)
Run the pipeline to produce `output.csv`:
```bash
python code/main.py --strategy B --provider gemini --input dataset/claims.csv --output output.csv
```

Parameters:
- `--strategy`: `A` (Gemini End-to-End) or `B` (Staged pipeline, default).
- `--provider`: `gemini` (default) or `openrouter` (for Strategy B variant).
- `--input`: Path to inputs (default: `dataset/claims.csv`).
- `--output`: Path to write predictions (default: `output.csv`).

---

## 4. Running Evaluation

Run the evaluation suite on `dataset/sample_claims.csv` to calculate accuracy metrics, output the confusion matrix, and generate the evaluation report:
```bash
python code/evaluation/main.py
```
Outputs the report to `code/evaluation/evaluation_report.md`.
