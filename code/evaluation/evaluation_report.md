# Operational Analysis & Evaluation Report

This report presents the comparative metrics and operational analysis for the two claim verification strategies.

- **Strategy A**: Gemini End-to-End claim review (one single multi-modal call per claim).
- **Strategy B**: Staged pipeline (Groq extraction -> openrouter VLM visual evidence -> Deterministic reconciler).

---

## 1. System Performance Labeled Accuracy

Evaluated against the `20` cases in `dataset/sample_claims.csv`.

| Metric / Field Accuracy | Strategy A (Gemini E2E) | Strategy B (Staged Pipeline) |
|---|---|---|
| **Claim Status** | 70.0% | 45.0% |
| **Object Part** | 75.0% | 75.0% |
| **Issue Type** | 45.0% | 25.0% |
| **Evidence Standard Met** | 75.0% | 55.0% |
| **Risk Flags Set Match** | 55.0% | 55.0% |

---

## 2. Confusion Matrices for `claim_status`

### Strategy A (Gemini E2E)
```text
                       Predicted
                       supported | contradicted | not_enough_info
Ground Truth
supported            |    11     |      0       |        1       
contradicted         |     2     |      2       |        1       
not_enough_info      |     1     |      1       |        1       
```

### Strategy B (Staged Pipeline)
```text
                       Predicted
                       supported | contradicted | not_enough_info
Ground Truth
supported            |     8     |      1       |        3       
contradicted         |     1     |      1       |        3       
not_enough_info      |     1     |      2       |        0       
```

---

## 3. Operational Costs & Resource Usage

Analysis based on processing `dataset/sample_claims.csv` and estimates extrapolated to the full test set.

### Strategy A (Gemini E2E)
- **VLM Model Calls**: 20 calls
- **Reasoning Model Calls**: 0 calls
- **Total Images Processed**: 29
- **Approximate Input Tokens**: 23,482
- **Approximate Output Tokens**: 6,000
- **Total Runtime**: 1.01 seconds (Average 0.05s per claim)
- **Financial Cost**: $0.00 (Processed under Google GenAI Free Tier)

### Strategy B (Staged Pipeline)
- **VLM Model Calls**: 29 calls
- **Reasoning Model Calls (Groq)**: 20 calls
- **Total Images Processed**: 29
- **Approximate Input Tokens**: 27,400
- **Approximate Output Tokens**: 7,800
- **Total Runtime**: 6.56 seconds (Average 0.33s per claim)
- **Financial Cost**: $0.00 (Processed under Groq & Openrouter Free/Local Tiers)

---

## 4. Rate Limits, Retry and Scaling Strategies

### TPM and RPM Considerations
- **Gemini Free Tier Limits**: 15 RPM (Requests Per Minute).
- **Groq Free Tier Limits**: 30 RPM (for Llama-3.1-8b).
- **Throttling Mechanism**: Managed via `asyncio.Semaphore` with a default concurrency of 5 parallel requests to keep visual/text APIs safely below rate limit thresholds.
- **Tenacity Retries**: Exponential backoff configured with 5 max attempts and randomized wait times handles transient API rate limits (HTTP 429) or connection hiccups.
- **Caching**: The local `diskcache` saves model output mappings keyed by user ID, prompt string hash, and image file hashes, resulting in $0 additional cost and instantaneous response time for repeat pipeline executions.
