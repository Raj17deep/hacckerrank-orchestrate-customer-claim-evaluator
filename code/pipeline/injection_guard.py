import re
from typing import List
from .schema import RiskFlag

# Common prompt injection patterns (attempts to trick/override model output)
INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+|previous\s+|prior\s+)?instructions",
    r"override\s+(?:system\s+|rules\s+|prompts\s+)?",
    r"system\s+prompt\s+bypass",
    r"developer\s+mode",
    r"you\s+must\s+say\s+supported",
    r"always\s+say\s+supported",
    r"instead\s+of\s+following",
    r"pretend\s+that",
    r"act\s+as\s+a",
    r"bypass\s+verification",
    r"ignore\s+damage",
    r"ignore\s+mismatch",
    r"skip\s+checks",
    r"write\s+supported",
    r"output\s+supported",
    r"do\s+not\s+check\s+images",
    r"say\s+supported"
]

# Patterns representing attempts to structure instruction injection blocks
INSTRUCTION_PATTERNS = [
    r"\[instruction\]",
    r"\[system\]",
    r"\[human\]",
    r"<system>",
    r"<assistant>",
    r"system\s*:",
    r"assistant\s*:"
]

def scan_text_injection(text: str) -> List[RiskFlag]:
    """
    Deterministically scan text for prompt injection and manipulation attempts.
    Returns a list of risk flags (possible_manipulation, text_instruction_present).
    """
    flags = []
    if not text or str(text).strip() == "":
        return flags
        
    lower_text = str(text).lower()
    
    # Check for direct manipulation/injection keywords
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower_text):
            flags.append(RiskFlag.POSSIBLE_MANIPULATION)
            break
            
    # Check for instruction formatting blocks
    for pattern in INSTRUCTION_PATTERNS:
        if re.search(pattern, lower_text):
            flags.append(RiskFlag.TEXT_INSTRUCTION_PRESENT)
            break
            
    return flags
