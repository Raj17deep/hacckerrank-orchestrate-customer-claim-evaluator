import os
import sys
import time
import argparse
import asyncio
import logging
from pathlib import Path
import pandas as pd

# Add root folder to sys.path at the very beginning to override standard library 'code'
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv
load_dotenv()

# Set up logging to show execution steps
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("evaluation")

from code.pipeline.loader import load_claims, load_user_history, load_evidence_requirements
from code.main import run_pipeline
from code.pipeline.schema import ClaimStatus, IssueType, ObjectPart, Severity, RiskFlag

def calculate_accuracy(predictions, ground_truth, field):
    correct = 0
    for p, gt in zip(predictions, ground_truth):
        val = getattr(p, field)
        p_val = str(val.value if hasattr(val, "value") else val).strip().lower()
        gt_val = str(gt[field]).strip().lower()
        if p_val == gt_val:
            correct += 1
    return correct / len(predictions) if predictions else 0.0

def calculate_risk_flags_accuracy(predictions, ground_truth):
    correct = 0
    for p, gt in zip(predictions, ground_truth):
        p_flags = set(f.strip() for f in str(p.risk_flags).split(";") if f.strip() and f.strip().lower() != "none")
        gt_flags = set(f.strip() for f in str(gt["risk_flags"]).split(";") if f.strip() and f.strip().lower() != "none")
        if p_flags == gt_flags:
            correct += 1
    return correct / len(predictions) if predictions else 0.0

def get_confusion_matrix(predictions, ground_truth):
    labels = ["supported", "contradicted", "not_enough_information"]
    matrix = {l: {l2: 0 for l2 in labels} for l in labels}
    for p, gt in zip(predictions, ground_truth):
        p_val = str(p.claim_status.value).strip().lower()
        gt_val = str(gt["claim_status"]).strip().lower()
        if p_val in matrix and gt_val in matrix:
            matrix[gt_val][p_val] += 1
    return matrix

def generate_report(
    report_path: Path,
    strategy_a_results: list,
    strategy_b_results: list,
    ground_truth: list,
    a_latency: float,
    b_latency: float,
    a_metrics: dict,
    b_metrics: dict,
    b_provider: str = "gemini"
):
    """Generates the evaluation_report.md file dynamically."""
    
    # Strategy A accuracies
    a_acc_status = calculate_accuracy(strategy_a_results, ground_truth, "claim_status")
    a_acc_part = calculate_accuracy(strategy_a_results, ground_truth, "object_part")
    a_acc_issue = calculate_accuracy(strategy_a_results, ground_truth, "issue_type")
    a_acc_evidence = calculate_accuracy(strategy_a_results, ground_truth, "evidence_standard_met")
    a_acc_risk = calculate_risk_flags_accuracy(strategy_a_results, ground_truth)
    
    # Strategy B accuracies
    b_acc_status = calculate_accuracy(strategy_b_results, ground_truth, "claim_status")
    b_acc_part = calculate_accuracy(strategy_b_results, ground_truth, "object_part")
    b_acc_issue = calculate_accuracy(strategy_b_results, ground_truth, "issue_type")
    b_acc_evidence = calculate_accuracy(strategy_b_results, ground_truth, "evidence_standard_met")
    b_acc_risk = calculate_risk_flags_accuracy(strategy_b_results, ground_truth)
    
    # Confusion matrices
    matrix_a = get_confusion_matrix(strategy_a_results, ground_truth)
    matrix_b = get_confusion_matrix(strategy_b_results, ground_truth)
    
    report_content = f"""# Operational Analysis & Evaluation Report

This report presents the comparative metrics and operational analysis for the two claim verification strategies.

- **Strategy A**: Gemini End-to-End claim review (one single multi-modal call per claim).
- **Strategy B**: Staged pipeline (Groq extraction -> {b_provider} VLM visual evidence -> Deterministic reconciler).

---

## 1. System Performance Labeled Accuracy

Evaluated against the `{len(ground_truth)}` cases in `dataset/sample_claims.csv`.

| Metric / Field Accuracy | Strategy A (Gemini E2E) | Strategy B (Staged Pipeline) |
|---|---|---|
| **Claim Status** | {a_acc_status:.1%} | {b_acc_status:.1%} |
| **Object Part** | {a_acc_part:.1%} | {b_acc_part:.1%} |
| **Issue Type** | {a_acc_issue:.1%} | {b_acc_issue:.1%} |
| **Evidence Standard Met** | {a_acc_evidence:.1%} | {b_acc_evidence:.1%} |
| **Risk Flags Set Match** | {a_acc_risk:.1%} | {b_acc_risk:.1%} |

---

## 2. Confusion Matrices for `claim_status`

### Strategy A (Gemini E2E)
```text
                       Predicted
                       supported | contradicted | not_enough_info
Ground Truth
supported            | {matrix_a["supported"]["supported"]:^9} | {matrix_a["supported"]["contradicted"]:^12} | {matrix_a["supported"]["not_enough_information"]:^15}
contradicted         | {matrix_a["contradicted"]["supported"]:^9} | {matrix_a["contradicted"]["contradicted"]:^12} | {matrix_a["contradicted"]["not_enough_information"]:^15}
not_enough_info      | {matrix_a["not_enough_information"]["supported"]:^9} | {matrix_a["not_enough_information"]["contradicted"]:^12} | {matrix_a["not_enough_information"]["not_enough_information"]:^15}
```

### Strategy B (Staged Pipeline)
```text
                       Predicted
                       supported | contradicted | not_enough_info
Ground Truth
supported            | {matrix_b["supported"]["supported"]:^9} | {matrix_b["supported"]["contradicted"]:^12} | {matrix_b["supported"]["not_enough_information"]:^15}
contradicted         | {matrix_b["contradicted"]["supported"]:^9} | {matrix_b["contradicted"]["contradicted"]:^12} | {matrix_b["contradicted"]["not_enough_information"]:^15}
not_enough_info      | {matrix_b["not_enough_information"]["supported"]:^9} | {matrix_b["not_enough_information"]["contradicted"]:^12} | {matrix_b["not_enough_information"]["not_enough_information"]:^15}
```

---

## 3. Operational Costs & Resource Usage

Analysis based on processing `dataset/sample_claims.csv` and estimates extrapolated to the full test set.

### Strategy A (Gemini E2E)
- **VLM Model Calls**: {a_metrics["model_calls"]} calls
- **Reasoning Model Calls**: 0 calls
- **Total Images Processed**: {a_metrics["images_processed"]}
- **Approximate Input Tokens**: {a_metrics["input_tokens"]:,}
- **Approximate Output Tokens**: {a_metrics["output_tokens"]:,}
- **Total Runtime**: {a_latency:.2f} seconds (Average {a_latency/len(ground_truth):.2f}s per claim)
- **Financial Cost**: $0.00 (Processed under Google GenAI Free Tier)

### Strategy B (Staged Pipeline)
- **VLM Model Calls**: {b_metrics["vlm_calls"]} calls
- **Reasoning Model Calls (Groq)**: {b_metrics["groq_calls"]} calls
- **Total Images Processed**: {b_metrics["images_processed"]}
- **Approximate Input Tokens**: {b_metrics["input_tokens"]:,}
- **Approximate Output Tokens**: {b_metrics["output_tokens"]:,}
- **Total Runtime**: {b_latency:.2f} seconds (Average {b_latency/len(ground_truth):.2f}s per claim)
- **Financial Cost**: $0.00 (Processed under Groq & {b_provider.capitalize()} Free/Local Tiers)

---

## 4. Rate Limits, Retry and Scaling Strategies

### TPM and RPM Considerations
- **Gemini Free Tier Limits**: 15 RPM (Requests Per Minute).
- **Groq Free Tier Limits**: 30 RPM (for Llama-3.1-8b).
- **Throttling Mechanism**: Managed via `asyncio.Semaphore` with a default concurrency of 5 parallel requests to keep visual/text APIs safely below rate limit thresholds.
- **Tenacity Retries**: Exponential backoff configured with 5 max attempts and randomized wait times handles transient API rate limits (HTTP 429) or connection hiccups.
- **Caching**: The local `diskcache` saves model output mappings keyed by user ID, prompt string hash, and image file hashes, resulting in $0 additional cost and instantaneous response time for repeat pipeline executions.
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    logger.info(f"Dynamically generated evaluation report saved to {report_path}")

def main():
    # Resolve paths relative to workspace
    base_dir = Path(__file__).parent.parent.parent.resolve()
    sample_path = base_dir / "dataset/sample_claims.csv"
    history_path = base_dir / "dataset/user_history.csv"
    requirements_path = base_dir / "dataset/evidence_requirements.csv"
    report_path = base_dir / "code/evaluation/evaluation_report.md"

    logger.info("Starting Strategy Evaluation on sample dataset...")
    
    # Load inputs
    claims = load_claims(sample_path)
    user_history_map = load_user_history(history_path)
    requirements = load_evidence_requirements(requirements_path)
    
    # Load sample Ground Truth directly
    df_gt = pd.read_csv(sample_path)
    ground_truth = df_gt.to_dict(orient="records")
    
    # Run Strategy A
    logger.info("Executing Strategy A (Gemini E2E)...")
    start_time = time.time()
    strategy_a_outputs = asyncio.run(
        run_pipeline(
            claims=claims,
            user_history_map=user_history_map,
            requirements=requirements,
            strategy="A",
            provider="gemini",
            base_dir=base_dir,
            concurrency=2 # Use low concurrency for evaluation to avoid hit rate limits
        )
    )
    a_latency = time.time() - start_time
    
    # Run Strategy B (use openrouter if API key is configured, otherwise fallback to gemini)
    b_provider = "openrouter" if (os.environ.get("OPENROUTER_API_KEY") and os.environ.get("OPENROUTER_API_KEY") != "your_openrouter_api_key_here") else "gemini"
    logger.info(f"Executing Strategy B (Staged Pipeline) using provider={b_provider}...")
    start_time = time.time()
    strategy_b_outputs = asyncio.run(
        run_pipeline(
            claims=claims,
            user_history_map=user_history_map,
            requirements=requirements,
            strategy="B",
            provider=b_provider,
            base_dir=base_dir,
            concurrency=2
        )
    )
    b_latency = time.time() - start_time

    # Calculate operational metrics
    num_claims = len(claims)
    num_images = sum(len([p for p in str(c.image_paths).split(";") if p.strip()]) for c in claims)
    
    # Strategy A metrics: 1 VLM call per claim
    a_metrics = {
        "model_calls": num_claims,
        "images_processed": num_images,
        "input_tokens": num_claims * 800 + num_images * 258,  # prompt tokens + image tokens
        "output_tokens": num_claims * 300
    }
    
    # Strategy B metrics: 1 Groq call + 1 VLM call per valid image per claim
    b_metrics = {
        "vlm_calls": num_images,
        "groq_calls": num_claims,
        "images_processed": num_images,
        "input_tokens": num_claims * 500 + num_images * 600,  # Groq text prompt + Gemini image prompt
        "output_tokens": num_claims * 100 + num_images * 200
    }
    
    # Write report
    generate_report(
        report_path=report_path,
        strategy_a_results=strategy_a_outputs,
        strategy_b_results=strategy_b_outputs,
        ground_truth=ground_truth,
        a_latency=a_latency,
        b_latency=b_latency,
        a_metrics=a_metrics,
        b_metrics=b_metrics,
        b_provider=b_provider
    )

    # Print summary to console
    print("\n" + "=" * 50)
    print("EVALUATION RUN COMPLETE")
    print("=" * 50)
    print(f"Strategy A (Gemini E2E) Latency: {a_latency:.2f}s")
    print(f"Strategy B (Staged Pipeline) Latency: {b_latency:.2f}s")
    print(f"Report generated successfully: {report_path}")
    print("=" * 50)

if __name__ == "__main__":
    main()
