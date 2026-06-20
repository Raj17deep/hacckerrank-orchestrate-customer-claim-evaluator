from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
import logging

# Configure logger
logger = logging.getLogger("pipeline.schema")

# Helper to coerce values to allowed enums
def coerce_enum(value: str, enum_class: type, default: str) -> str:
    if not value:
        return default
    clean_val = str(value).strip().lower().replace(" ", "_")
    for e in enum_class:
        if e.value == clean_val:
            return e.value
    
    # Try a fallback logic: check if any enum matches part of the value
    for e in enum_class:
        if e.value in clean_val or clean_val in e.value:
            logger.warning(f"Partial match found. Coercing '{value}' to '{e.value}' in {enum_class.__name__}")
            return e.value

    logger.warning(f"Value '{value}' not found in {enum_class.__name__}. Coercing to default '{default}'")
    return default

class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFORMATION = "not_enough_information"

class IssueType(str, Enum):
    DENT = "dent"
    SCRATCH = "scratch"
    CRACK = "crack"
    GLASS_SHATTER = "glass_shatter"
    BROKEN_PART = "broken_part"
    MISSING_PART = "missing_part"
    TORN_PACKAGING = "torn_packaging"
    CRUSHED_PACKAGING = "crushed_packaging"
    WATER_DAMAGE = "water_damage"
    STAIN = "stain"
    NONE = "none"
    UNKNOWN = "unknown"

class ObjectPart(str, Enum):
    # Car parts
    FRONT_BUMPER = "front_bumper"
    REAR_BUMPER = "rear_bumper"
    DOOR = "door"
    HOOD = "hood"
    WINDSHIELD = "windshield"
    SIDE_MIRROR = "side_mirror"
    HEADLIGHT = "headlight"
    TAILLIGHT = "taillight"
    FENDER = "fender"
    QUARTER_PANEL = "quarter_panel"
    BODY = "body"
    
    # Laptop parts
    SCREEN = "screen"
    KEYBOARD = "keyboard"
    TRACKPAD = "trackpad"
    HINGE = "hinge"
    LID = "lid"
    CORNER = "corner"
    PORT = "port"
    BASE = "base"
    
    # Package parts
    BOX = "box"
    PACKAGE_CORNER = "package_corner"
    PACKAGE_SIDE = "package_side"
    SEAL = "seal"
    LABEL = "label"
    CONTENTS = "contents"
    ITEM = "item"
    
    # General fallback
    UNKNOWN = "unknown"

class RiskFlag(str, Enum):
    NONE = "none"
    BLURRY_IMAGE = "blurry_image"
    CROPPED_OR_OBSTRUCTED = "cropped_or_obstructed"
    LOW_LIGHT_OR_GLARE = "low_light_or_glare"
    WRONG_ANGLE = "wrong_angle"
    WRONG_OBJECT = "wrong_object"
    WRONG_OBJECT_PART = "wrong_object_part"
    DAMAGE_NOT_VISIBLE = "damage_not_visible"
    CLAIM_MISMATCH = "claim_mismatch"
    POSSIBLE_MANIPULATION = "possible_manipulation"
    NON_ORIGINAL_IMAGE = "non_original_image"
    TEXT_INSTRUCTION_PRESENT = "text_instruction_present"
    USER_HISTORY_RISK = "user_history_risk"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"

class Severity(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"

class ClaimInput(BaseModel):
    user_id: str
    image_paths: str
    user_claim: str
    claim_object: str

class UserHistory(BaseModel):
    user_id: str
    past_claim_count: int
    accept_claim: int
    manual_review_claim: int
    rejected_claim: int
    last_90_days_claim_count: int
    history_flags: str
    history_summary: str

class EvidenceRequirement(BaseModel):
    requirement_id: str
    claim_object: str
    applies_to: str
    minimum_image_evidence: str

class ExtractedClaim(BaseModel):
    claim_object_part: ObjectPart
    issue_type: IssueType

    @field_validator("claim_object_part", mode="before")
    @classmethod
    def validate_part(cls, v: str) -> ObjectPart:
        return ObjectPart(coerce_enum(v, ObjectPart, "unknown"))

    @field_validator("issue_type", mode="before")
    @classmethod
    def validate_issue(cls, v: str) -> IssueType:
        return IssueType(coerce_enum(v, IssueType, "unknown"))

class ImageEvidence(BaseModel):
    image_id: str
    object_part: ObjectPart
    issue_type: IssueType
    severity: Severity
    confidence: float
    description: str
    risk_flags: List[RiskFlag] = Field(default_factory=list)

    @field_validator("object_part", mode="before")
    @classmethod
    def validate_part(cls, v: str) -> ObjectPart:
        return ObjectPart(coerce_enum(v, ObjectPart, "unknown"))

    @field_validator("issue_type", mode="before")
    @classmethod
    def validate_issue(cls, v: str) -> IssueType:
        return IssueType(coerce_enum(v, IssueType, "unknown"))

    @field_validator("severity", mode="before")
    @classmethod
    def validate_severity(cls, v: str) -> Severity:
        return Severity(coerce_enum(v, Severity, "unknown"))

class ClaimOutput(BaseModel):
    user_id: str
    image_paths: str
    user_claim: str
    claim_object: str
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    risk_flags: str  # Semicolon-separated risk flags, or 'none'
    issue_type: IssueType
    object_part: ObjectPart
    claim_status: ClaimStatus
    claim_status_justification: str
    supporting_image_ids: str  # Semicolon-separated list or 'none'
    valid_image: bool
    severity: Severity

    @field_validator("issue_type", mode="before")
    @classmethod
    def validate_issue_type(cls, v: str) -> IssueType:
        return IssueType(coerce_enum(v, IssueType, "unknown"))

    @field_validator("object_part", mode="before")
    @classmethod
    def validate_object_part(cls, v: str) -> ObjectPart:
        return ObjectPart(coerce_enum(v, ObjectPart, "unknown"))

    @field_validator("claim_status", mode="before")
    @classmethod
    def validate_claim_status(cls, v: str) -> ClaimStatus:
        return ClaimStatus(coerce_enum(v, ClaimStatus, "not_enough_information"))

    @field_validator("severity", mode="before")
    @classmethod
    def validate_severity(cls, v: str) -> Severity:
        return Severity(coerce_enum(v, Severity, "unknown"))

    @field_validator("risk_flags", mode="before")
    @classmethod
    def validate_risk_flags(cls, v: str) -> str:
        if not v or str(v).strip().lower() in ("none", "nan", ""):
            return "none"
        flags = [f.strip() for f in str(v).split(";") if f.strip()]
        valid_flags = []
        for f in flags:
            try:
                valid_flags.append(RiskFlag(f).value)
            except ValueError:
                logger.warning(f"Coercing invalid risk flag '{f}' by ignoring it")
        if not valid_flags:
            return "none"
        # Remove duplicates while preserving order
        unique_flags = []
        for f in valid_flags:
            if f not in unique_flags:
                unique_flags.append(f)
        if "none" in unique_flags and len(unique_flags) > 1:
            unique_flags.remove("none")
        return ";".join(unique_flags)
