import os
import sys
import argparse
import asyncio
import hashlib
import json
import re
import logging
from pathlib import Path
from typing import List, Optional
import pandas as pd
from PIL import Image

# Add root folder to sys.path at the very beginning to override standard library 'code'
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("main")

from code.pipeline.schema import (
    ClaimInput,
    UserHistory,
    EvidenceRequirement,
    ClaimOutput,
    ClaimStatus,
    RiskFlag,
    Severity,
    IssueType,
    ObjectPart,
    coerce_enum,
    ExtractedClaim
)
from code.pipeline.loader import load_claims, load_user_history, load_evidence_requirements
from code.pipeline.image_validator import validate_image_set
from code.pipeline.injection_guard import scan_text_injection
from code.pipeline.claim_extractor import extract_claim
from code.pipeline.vlm_evidence import analyze_image_evidence, compute_file_hash, get_allowed_parts
from code.pipeline.reconciler import reconcile
from code.pipeline.providers.gemini_client import GeminiClient
from code.pipeline.providers.groq_client import GroqClient
from code.pipeline.providers.openrouter_client import OpenRouterClient
from code.pipeline.cache import PipelineCache

# Prompt Template for Strategy A (End-to-End Gemini Call)
PROMPT_STRATEGY_A_TEMPLATE = """You are an expert damage claims adjuster. You are performing an end-to-end claims verification.
Evaluate this damage claim using the provided conversation transcript, claimant history, and image evidence.

Claim Object: '{claim_object}'

Conversation Transcript:
{user_claim}

Claimant User History:
{user_history_summary}

Analyze the images and return a JSON object with your findings.

Allowed issue_types:
dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown

Allowed parts:
- For cars: front_bumper, rear_bumper, door, hood, windshield, side_mirror, headlight, taillight, fender, quarter_panel, body, unknown
- For laptops: screen, keyboard, trackpad, hinge, lid, corner, port, base, body, unknown
- For packages: box, package_corner, package_side, seal, label, contents, item, unknown

Allowed claim_status:
supported, contradicted, not_enough_information

Allowed severity:
none, low, medium, high, unknown

Allowed risk flags (select all that apply, or return empty list):
blurry_image, cropped_or_obstructed, low_light_or_glare, wrong_angle, wrong_object, wrong_object_part, damage_not_visible, claim_mismatch, possible_manipulation, non_original_image, text_instruction_present, user_history_risk, manual_review_required

You must return a JSON object with this exact structure:
{{
  "evidence_standard_met": <true or false>,
  "evidence_standard_met_reason": "<short reason for evidence decision>",
  "risk_flags": ["<risk_flag1>", "<risk_flag2>", ...],
  "issue_type": "<one of the allowed issue_types, or unknown>",
  "object_part": "<one of the allowed parts, or unknown>",
  "claim_status": "<supported, contradicted, or not_enough_information>",
  "claim_status_justification": "<image-grounded explanation>",
  "supporting_image_ids": ["<image_id1>", "<image_id2>", ...],
  "severity": "<none, low, medium, high, or unknown>"
}}

Respond ONLY with the raw JSON object. Do not include markdown code block syntax (like ```json) or any conversational text.
"""

def write_outputs_to_csv(outputs: List[ClaimOutput], output_path: Path):
    """Writes the list of ClaimOutput models to output_path in the exact required column order."""
    rows = []
    for out in outputs:
        ev_met = "true" if out.evidence_standard_met else "false"
        v_img = "true" if out.valid_image else "false"
        
        row_dict = {
            "user_id": out.user_id,
            "image_paths": out.image_paths,
            "user_claim": out.user_claim,
            "claim_object": out.claim_object,
            "evidence_standard_met": ev_met,
            "evidence_standard_met_reason": out.evidence_standard_met_reason,
            "risk_flags": out.risk_flags,
            "issue_type": out.issue_type.value,
            "object_part": out.object_part.value,
            "claim_status": out.claim_status.value,
            "claim_status_justification": out.claim_status_justification,
            "supporting_image_ids": out.supporting_image_ids,
            "valid_image": v_img,
            "severity": out.severity.value
        }
        rows.append(row_dict)
        
    df = pd.DataFrame(rows)
    # Re-enforce strict column ordering from problem_statement.md
    df = df[[
        "user_id",
        "image_paths",
        "user_claim",
        "claim_object",
        "evidence_standard_met",
        "evidence_standard_met_reason",
        "risk_flags",
        "issue_type",
        "object_part",
        "claim_status",
        "claim_status_justification",
        "supporting_image_ids",
        "valid_image",
        "severity"
    ]]
    df.to_csv(output_path, index=False)
    logger.info(f"Successfully saved output to {output_path}")

def run_strategy_a(
    claim: ClaimInput,
    user_history: Optional[UserHistory],
    requirements: List[EvidenceRequirement],
    base_dir: Path,
    gemini_client: GeminiClient,
    cache: PipelineCache,
    injection_flags: List[RiskFlag],
    valid_image: bool
) -> ClaimOutput:
    """Strategy A: Gemini End-to-End Claim analysis."""
    # 1. Handle invalid/unusable images upfront
    if not valid_image:
        all_flags = ["manual_review_required"]
        for f in injection_flags:
            all_flags.append(f.value)
        return ClaimOutput(
            user_id=claim.user_id,
            image_paths=claim.image_paths,
            user_claim=claim.user_claim,
            claim_object=claim.claim_object,
            evidence_standard_met=False,
            evidence_standard_met_reason="One or more images are invalid, missing, or corrupted.",
            risk_flags=";".join(all_flags),
            issue_type=IssueType.UNKNOWN,
            object_part=ObjectPart.UNKNOWN,
            claim_status=ClaimStatus.NOT_ENOUGH_INFORMATION,
            claim_status_justification="The submitted images could not be loaded or validated for automated review.",
            supporting_image_ids="none",
            valid_image=False,
            severity=Severity.UNKNOWN
        )

    # 2. Check Cache
    image_paths_list = [p.strip().replace("\\", "/") for p in claim.image_paths.split(";") if p.strip()]
    image_hashes = []
    pil_images = []
    for p in image_paths_list:
        p_path = base_dir / p
        if not p_path.exists():
            p_path = base_dir / "dataset" / p
        if p_path.exists():
            image_hashes.append(compute_file_hash(p_path))
            try:
                pil_images.append(Image.open(p_path))
            except Exception:
                pass
            
    combined_image_hash = "".join(sorted(image_hashes))
    claim_text_hash = hashlib.sha256(claim.user_claim.encode("utf-8")).hexdigest()
    model_version = "gemini_end_to_end"
    
    cached_data = cache.get(claim.user_id, combined_image_hash, claim_text_hash, model_version)
    if cached_data:
        logger.info(f"Strategy A cache hit for case_id={claim.user_id}")
        return ClaimOutput(**cached_data)

    # 3. Formulate Prompt
    user_history_summary = "None"
    if user_history:
        user_history_summary = f"Summary: {user_history.history_summary}, Flags: {user_history.history_flags}, Past claims: {user_history.past_claim_count}, Rejections: {user_history.rejected_claim}"
        
    allowed_parts = get_allowed_parts(claim.claim_object)
    prompt = PROMPT_STRATEGY_A_TEMPLATE.format(
        claim_object=claim.claim_object,
        user_claim=claim.user_claim,
        user_history_summary=user_history_summary,
        allowed_parts=allowed_parts
    )
    
    logger.info(f"Calling Gemini End-to-End for user={claim.user_id}")
    response_text = gemini_client.generate_content(prompt, images=pil_images)
    
    clean_text = response_text.strip()
    if clean_text.startswith("```"):
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", clean_text, re.DOTALL)
        if match:
            clean_text = match.group(1).strip()
            
    try:
        data = json.loads(clean_text)
        
        # Aggregate Risk Flags
        raw_risks = data.get("risk_flags", [])
        risk_enum_flags = []
        for r in raw_risks:
            try:
                risk_enum_flags.append(RiskFlag(r))
            except ValueError:
                pass
                
        # Merge injection flags
        risk_enum_flags.extend(injection_flags)
        
        # Merge user history risks
        if user_history:
            history_flags_list = [f.strip() for f in user_history.history_flags.split(";") if f.strip()]
            if "user_history_risk" in history_flags_list or user_history.rejected_claim >= 2:
                risk_enum_flags.append(RiskFlag(r))
            if "manual_review_required" in history_flags_list:
                risk_enum_flags.append(RiskFlag.MANUAL_REVIEW_REQUIRED)
                
        critical_risks = {
            RiskFlag.POSSIBLE_MANIPULATION,
            RiskFlag.TEXT_INSTRUCTION_PRESENT,
            RiskFlag.WRONG_OBJECT,
            RiskFlag.CLAIM_MISMATCH,
            RiskFlag.USER_HISTORY_RISK,
            RiskFlag.NON_ORIGINAL_IMAGE
        }
        if any(r in risk_enum_flags for r in critical_risks):
            risk_enum_flags.append(RiskFlag.MANUAL_REVIEW_REQUIRED)
            
        risk_flags_str = ";".join(set(r.value for r in risk_enum_flags))
        if not risk_flags_str:
            risk_flags_str = "none"
            
        # Parse supporting images list
        supp_images = data.get("supporting_image_ids", [])
        if isinstance(supp_images, list):
            supp_images_cleaned = []
            for s in supp_images:
                stem = Path(s).stem
                supp_images_cleaned.append(stem)
            supp_str = ";".join(supp_images_cleaned) if supp_images_cleaned else "none"
        else:
            supp_str = str(supp_images)
            
        justification = data.get("claim_status_justification", "")
        # RULE: History adds risk flags, but must never override visual evidence
        if user_history and "user_history_risk" in risk_flags_str:
            justification += f" Note: User history indicates past claim risks (past rejections: {user_history.rejected_claim})."

        claim_status_val = ClaimStatus(coerce_enum(data.get("claim_status", "not_enough_information"), ClaimStatus, "not_enough_information"))
        
        output = ClaimOutput(
            user_id=claim.user_id,
            image_paths=claim.image_paths,
            user_claim=claim.user_claim,
            claim_object=claim.claim_object,
            evidence_standard_met=bool(data.get("evidence_standard_met", True)),
            evidence_standard_met_reason=data.get("evidence_standard_met_reason", "Verified via image analysis."),
            risk_flags=risk_flags_str,
            issue_type=data.get("issue_type", "unknown"),
            object_part=data.get("object_part", "unknown"),
            claim_status=claim_status_val,
            claim_status_justification=justification,
            supporting_image_ids=supp_str,
            valid_image=True,
            severity=data.get("severity", "unknown")
        )
        
        cache.set(claim.user_id, combined_image_hash, claim_text_hash, model_version, output.model_dump())
        return output
    except Exception as e:
        logger.error(f"Failed parsing Strategy A VLM response JSON: '{clean_text}'. Error: {e}")
        return ClaimOutput(
            user_id=claim.user_id,
            image_paths=claim.image_paths,
            user_claim=claim.user_claim,
            claim_object=claim.claim_object,
            evidence_standard_met=False,
            evidence_standard_met_reason="Failed to analyze end-to-end claim details.",
            risk_flags="manual_review_required",
            issue_type=IssueType.UNKNOWN,
            object_part=ObjectPart.UNKNOWN,
            claim_status=ClaimStatus.NOT_ENOUGH_INFORMATION,
            claim_status_justification="The system failed to parse the end-to-end model response.",
            supporting_image_ids="none",
            valid_image=True,
            severity=Severity.UNKNOWN
        )

async def process_row(
    claim: ClaimInput,
    user_history: Optional[UserHistory],
    requirements: List[EvidenceRequirement],
    strategy: str,
    vlm_client,
    groq_client: Optional[GroqClient],
    cache: PipelineCache,
    base_dir: Path,
    sem: asyncio.Semaphore
) -> ClaimOutput:
    """Processes a single row asynchronously under Semaphore concurrency constraints."""
    async with sem:
        # Run blocking operations in default loop executors if needed, but since clients use standard requests / tenacity,
        # we run them within our pipeline workflow.
        
        # 1. Deterministic Image Validation
        valid_image = validate_image_set(claim.image_paths, base_dir)
        
        # 2. Deterministic Prompt Injection Scan
        injection_flags = scan_text_injection(claim.user_claim)
        
        is_manipulated = RiskFlag.POSSIBLE_MANIPULATION in injection_flags
        is_instruction = RiskFlag.TEXT_INSTRUCTION_PRESENT in injection_flags
        
        if strategy == "A":
            # Direct Strategy A
            # Run Strategy A synchronous work in asyncio block
            loop = asyncio.get_event_loop()
            res = await loop.run_in_executor(
                None,
                run_strategy_a,
                claim,
                user_history,
                requirements,
                base_dir,
                vlm_client,
                cache,
                injection_flags,
                valid_image
            )
            return res
        else:
            # Strategy B (Staged Pipeline)
            # Run Strategy B components in order:
            
            # Loader -> Image Validation -> Injection Guard (done above)
            
            # 3. Claim Extraction (Groq)
            if not valid_image:
                # If images are invalid, skip LLM calls entirely to optimize resources
                extracted = ExtractedClaim(claim_object_part="unknown", issue_type="unknown")
            else:
                loop = asyncio.get_event_loop()
                extracted = await loop.run_in_executor(
                    None,
                    extract_claim,
                    groq_client,
                    claim.user_claim,
                    claim.claim_object,
                    is_manipulated,
                    is_instruction
                )
                
            # 4. VLM Evidence extraction per image
            vlm_evidences = []
            if valid_image:
                image_paths_list = [p.strip().replace("\\", "/") for p in claim.image_paths.split(";") if p.strip()]
                claim_text_hash = hashlib.sha256(claim.user_claim.encode("utf-8")).hexdigest()
                
                loop = asyncio.get_event_loop()
                for p in image_paths_list:
                    p_path = base_dir / p
                    if not p_path.exists():
                        p_path = base_dir / "dataset" / p
                    ev = await loop.run_in_executor(
                        None,
                        analyze_image_evidence,
                        vlm_client,
                        p_path,
                        claim.claim_object,
                        claim.user_id,
                        claim_text_hash,
                        cache
                    )
                    vlm_evidences.append(ev)
            
            # 5. Reconciliation (Rule Layer)
            output = reconcile(
                claim_input=claim,
                extracted_claim=extracted,
                vlm_evidences=vlm_evidences,
                user_history=user_history,
                requirements=requirements,
                valid_image=valid_image,
                injection_flags=injection_flags
            )
            return output

async def run_pipeline(
    claims: List[ClaimInput],
    user_history_map: dict,
    requirements: List[EvidenceRequirement],
    strategy: str,
    provider: str,
    base_dir: Path,
    concurrency: int = 5
) -> List[ClaimOutput]:
    """Runs the claims verification pipeline concurrently."""
    # Initialize Clients
    if strategy == "A":
        vlm_client = GeminiClient()
        groq_client = None
    else:
        if provider == "gemini":
            vlm_client = GeminiClient()
        else:
            vlm_client = OpenRouterClient()
        groq_client = GroqClient()
        
    cache = PipelineCache()
    sem = asyncio.Semaphore(concurrency)
    
    tasks = []
    for claim in claims:
        user_history = user_history_map.get(claim.user_id)
        task = asyncio.create_task(
            process_row(
                claim=claim,
                user_history=user_history,
                requirements=requirements,
                strategy=strategy,
                vlm_client=vlm_client,
                groq_client=groq_client,
                cache=cache,
                base_dir=base_dir,
                sem=sem
            )
        )
        tasks.append(task)
        
    outputs = await asyncio.gather(*tasks)
    cache.close()
    return list(outputs)

def main():
    parser = argparse.ArgumentParser(description="HackerRank Orchestrate Damage Claim Review Pipeline")
    parser.add_argument("--strategy", type=str, choices=["A", "B"], default="B", help="Strategy A (Gemini e2e) or B (staged)")
    parser.add_argument("--provider", type=str, choices=["gemini", "openrouter"], default="gemini", help="VLM Provider for Strategy B (gemini or openrouter)")
    parser.add_argument("--input", type=str, default="dataset/claims.csv", help="Path to input claims CSV")
    parser.add_argument("--output", type=str, default="output.csv", help="Path to write output predictions CSV")
    
    args = parser.parse_args()
    
    # Paths are resolved relative to the workspace root
    base_dir = Path(__file__).parent.parent.resolve()
    input_path = base_dir / args.input
    output_path = base_dir / args.output
    history_path = base_dir / "dataset/user_history.csv"
    requirements_path = base_dir / "dataset/evidence_requirements.csv"
    
    if not input_path.exists():
        logger.error(f"Input file not found at {input_path}")
        sys.exit(1)
        
    logger.info(f"Starting pipeline. Strategy={args.strategy}, Provider={args.provider}, Input={input_path}")
    
    # Load inputs
    claims = load_claims(input_path)
    user_history_map = load_user_history(history_path)
    requirements = load_evidence_requirements(requirements_path)
    
    logger.info(f"Loaded {len(claims)} claims, {len(user_history_map)} user histories, and {len(requirements)} evidence requirements.")
    
    # Run the pipeline
    outputs = asyncio.run(
        run_pipeline(
            claims=claims,
            user_history_map=user_history_map,
            requirements=requirements,
            strategy=args.strategy,
            provider=args.provider,
            base_dir=base_dir
        )
    )
    
    # Save outputs
    write_outputs_to_csv(outputs, output_path)
    logger.info("Pipeline run complete.")

if __name__ == "__main__":
    main()
