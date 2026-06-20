import json
import re
import logging
from .schema import ExtractedClaim, ObjectPart, IssueType
from .providers.groq_client import GroqClient

logger = logging.getLogger("pipeline.claim_extractor")

SYSTEM_PROMPT_TEMPLATE = """You are an AI assistant that extracts damage claim details from a customer support chat transcript.
You must extract the specific physical part of the object claimed to be damaged, and the specific issue/damage type reported.

Allowed issue_types:
dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown

Allowed parts for claim_object '{claim_object}':
{allowed_parts}

You must return a JSON object with the exact keys:
{{
  "claim_object_part": "<one of the allowed parts, or unknown>",
  "issue_type": "<one of the allowed issue_types, or unknown>"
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

def sanitize_claim_text(user_claim: str, is_manipulated: bool, is_instruction: bool) -> str:
    """
    If injection guard flagged prompt manipulation or instruction,
    we can sanitize the text to ignore override commands while keeping the main text context.
    """
    if not user_claim:
        return ""
    
    if is_manipulated or is_instruction:
        logger.warning("Sanitizing user claim text due to flagged prompt injection/manipulation.")
        # Replace obvious malicious overrides or return a simplified version focusing only on nouns/verbs
        # For simplicity, we remove sentences containing "ignore", "override", "bypass", "always say"
        lines = user_claim.split("|")
        sanitized_lines = []
        for line in lines:
            lower_line = line.lower()
            if any(kw in lower_line for kw in ["ignore", "override", "bypass", "always say", "you must"]):
                continue
            sanitized_lines.append(line)
        return "|".join(sanitized_lines)
    return user_claim

def extract_claim(groq_client: GroqClient, user_claim: str, claim_object: str, is_manipulated: bool, is_instruction: bool) -> ExtractedClaim:
    """
    Calls Groq to extract the claimed part and issue.
    """
    sanitized_text = sanitize_claim_text(user_claim, is_manipulated, is_instruction)
    
    allowed_parts = get_allowed_parts(claim_object)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        claim_object=claim_object,
        allowed_parts=allowed_parts
    )
    
    prompt = f"Transcript:\n{sanitized_text}\n\nExtract the JSON output."
    
    response_text = groq_client.generate_content(prompt, system_prompt=system_prompt)
    
    # Strip any markdown code blocks if the model wrapped it
    clean_text = response_text.strip()
    if clean_text.startswith("```"):
        # Match content inside ```json ... ``` or ``` ... ```
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", clean_text, re.DOTALL)
        if match:
            clean_text = match.group(1).strip()
            
    try:
        data = json.loads(clean_text)
        return ExtractedClaim(
            claim_object_part=data.get("claim_object_part", "unknown"),
            issue_type=data.get("issue_type", "unknown")
        )
    except Exception as e:
        logger.error(f"Failed to parse Groq extraction JSON: {clean_text}. Error: {e}")
        # Return fallback
        return ExtractedClaim(claim_object_part="unknown", issue_type="unknown")
