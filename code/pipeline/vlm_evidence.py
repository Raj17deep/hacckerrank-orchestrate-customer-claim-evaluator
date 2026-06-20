import json
import re
import logging
import hashlib
from pathlib import Path
from PIL import Image
from .schema import ImageEvidence, ObjectPart, IssueType, Severity, RiskFlag
from .providers.gemini_client import GeminiClient
from .providers.openrouter_client import OpenRouterClient
from .cache import PipelineCache

logger = logging.getLogger("pipeline.vlm_evidence")

SYSTEM_PROMPT_TEMPLATE = """You are an expert visual claims adjuster. Your job is to describe the visual facts present in the submitted image.
Do not decide the final claim status. Focus only on describing the objects, parts, damages, and quality issues visible in this specific photo.

Analyze the image for the claim_object: '{claim_object}'

Allowed values for 'object_part':
{allowed_parts}

Allowed values for 'issue_type':
dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown

Allowed values for 'severity':
none, low, medium, high, unknown

Allowed risk flags (select all that apply, return empty list if none):
blurry_image, cropped_or_obstructed, low_light_or_glare, wrong_angle, wrong_object, wrong_object_part, damage_not_visible, non_original_image

You must return a JSON object with this exact structure:
{{
  "object_part": "<one of the allowed parts, or unknown>",
  "issue_type": "<one of the allowed issue_types, or unknown>",
  "severity": "<one of the allowed severity values, or unknown>",
  "confidence": <float confidence score between 0.0 and 1.0>,
  "description": "<concise description of what is visually visible, grounded in the image>",
  "risk_flags": ["<risk_flag1>", "<risk_flag2>", ...]
}}

Respond ONLY with the raw JSON object. Do not include markdown code block syntax (like ```json) or any conversational text.
"""

CAR_PARTS = ["front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror", "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"]
LAPTOP_PARTS = ["screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown"]
PACKAGE_PARTS = ["box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown"]

def get_allowed_parts(claim_object: str) -> str:
    obj = str(claim_object).strip().lower()
    if obj == "car":
        return ", ".join(CAR_PARTS)
    elif obj == "laptop":
        return ", ".join(LAPTOP_PARTS)
    elif obj == "package":
        return ", ".join(PACKAGE_PARTS)
    return "unknown"

def compute_file_hash(filepath: Path) -> str:
    """Computes SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def analyze_image_evidence(
    client,  # GeminiClient or OpenRouterClient
    image_path: Path,
    claim_object: str,
    case_id: str,
    claim_text_hash: str,
    cache: PipelineCache
) -> ImageEvidence:
    """
    Performs visual analysis on a single image. Uses disk cache to avoid redundant calls.
    """
    image_hash = compute_file_hash(image_path)
    model_version = client.__class__.__name__

    # Try cache first
    cached_data = cache.get(case_id, image_hash, claim_text_hash, model_version)
    if cached_data:
        logger.info(f"VLM cache hit for case_id={case_id}, image={image_path.name}")
        try:
            return ImageEvidence(**cached_data)
        except Exception as e:
            logger.warning(f"Failed parsing cached evidence data: {e}. Re-querying.")

    # Image loading
    try:
        pil_img = Image.open(image_path)
    except Exception as e:
        logger.error(f"Failed to open image file {image_path}: {e}")
        return ImageEvidence(
            image_id=image_path.stem,
            object_part="unknown",
            issue_type="unknown",
            severity="unknown",
            confidence=0.0,
            description=f"Error reading image: {str(e)}"
        )

    # Prompt generation
    allowed_parts = get_allowed_parts(claim_object)
    prompt = SYSTEM_PROMPT_TEMPLATE.format(
        claim_object=claim_object,
        allowed_parts=allowed_parts
    )

    logger.info(f"Calling VLM ({model_version}) for case_id={case_id}, image={image_path.name}")
    response_text = client.generate_content(prompt, images=[pil_img])
    
    clean_text = response_text.strip()
    if clean_text.startswith("```"):
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", clean_text, re.DOTALL)
        if match:
            clean_text = match.group(1).strip()

    try:
        data = json.loads(clean_text)
        evidence = ImageEvidence(
            image_id=image_path.stem,
            object_part=data.get("object_part", "unknown"),
            issue_type=data.get("issue_type", "unknown"),
            severity=data.get("severity", "unknown"),
            confidence=float(data.get("confidence", 0.5)),
            description=data.get("description", ""),
            risk_flags=[RiskFlag(f) for f in data.get("risk_flags", []) if f in RiskFlag.__members__.values()]
        )
        
        # Save to cache
        cache.set(case_id, image_hash, claim_text_hash, model_version, evidence.model_dump())
        return evidence
    except Exception as e:
        logger.error(f"Failed parsing VLM response JSON: '{clean_text}'. Error: {e}")
        return ImageEvidence(
            image_id=image_path.stem,
            object_part="unknown",
            issue_type="unknown",
            severity="unknown",
            confidence=0.0,
            description="Failed to analyze visual evidence."
        )
