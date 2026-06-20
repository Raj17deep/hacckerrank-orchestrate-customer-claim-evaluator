import logging
from typing import List, Optional, Dict
from .schema import (
    ClaimInput,
    ExtractedClaim,
    ImageEvidence,
    UserHistory,
    EvidenceRequirement,
    ClaimOutput,
    ClaimStatus,
    RiskFlag,
    Severity,
    IssueType,
    ObjectPart
)

logger = logging.getLogger("pipeline.reconciler")

# Helper to check if issue types are compatible
def is_issue_compatible(claimed_issue: IssueType, visible_issue: IssueType) -> bool:
    if claimed_issue == visible_issue:
        return True
    
    # Generic mappings/aliases
    damage_issues = {IssueType.DENT, IssueType.SCRATCH, IssueType.CRACK, IssueType.GLASS_SHATTER, IssueType.BROKEN_PART}
    packaging_issues = {IssueType.TORN_PACKAGING, IssueType.CRUSHED_PACKAGING}
    
    if claimed_issue in damage_issues and visible_issue in damage_issues:
        return True
    if claimed_issue in packaging_issues and visible_issue in packaging_issues:
        return True
    
    return False

def reconcile(
    claim_input: ClaimInput,
    extracted_claim: ExtractedClaim,
    vlm_evidences: List[ImageEvidence],
    user_history: Optional[UserHistory],
    requirements: List[EvidenceRequirement],
    valid_image: bool,
    injection_flags: List[RiskFlag]
) -> ClaimOutput:
    """
    Reconciles all evidence and claims to produce the final ClaimOutput.
    """
    # 1. Handle invalid/unusable images upfront
    if not valid_image or not vlm_evidences:
        all_flags = ["manual_review_required"]
        for f in injection_flags:
            all_flags.append(f.value)
        
        return ClaimOutput(
            user_id=claim_input.user_id,
            image_paths=claim_input.image_paths,
            user_claim=claim_input.user_claim,
            claim_object=claim_input.claim_object,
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

    # 2. Extract visual evidence indicators
    has_wrong_object = any(RiskFlag.WRONG_OBJECT in ev.risk_flags for ev in vlm_evidences)
    has_wrong_part = any(RiskFlag.WRONG_OBJECT_PART in ev.risk_flags for ev in vlm_evidences)
    has_blurry = any(RiskFlag.BLURRY_IMAGE in ev.risk_flags for ev in vlm_evidences)
    has_wrong_angle = any(RiskFlag.WRONG_ANGLE in ev.risk_flags for ev in vlm_evidences)
    has_not_visible = any(RiskFlag.DAMAGE_NOT_VISIBLE in ev.risk_flags for ev in vlm_evidences)
    
    # Assess if there's any valid visual evidence showing the correct part
    # A picture is a candidate if it matches the claimed part and object
    candidate_evidences = []
    for ev in vlm_evidences:
        part_match = (ev.object_part == extracted_claim.claim_object_part) or (ev.object_part == ObjectPart.BODY and claim_input.claim_object == "car")
        if part_match and RiskFlag.WRONG_OBJECT not in ev.risk_flags:
            candidate_evidences.append(ev)

    # 3. Evaluate Evidence Requirements
    evidence_standard_met = True
    evidence_standard_met_reason = "The claimed part is visible and the damage can be verified from the submitted images."
    
    # Find matching requirements
    active_reqs = []
    claimed_issue = extracted_claim.issue_type
    
    for req in requirements:
        if req.claim_object != "all" and req.claim_object != claim_input.claim_object:
            continue
        
        # Check applies_to
        applies = False
        applies_to_lower = req.applies_to.lower()
        if "general" in applies_to_lower or "reviewability" in applies_to_lower:
            applies = True
        elif "multi-image" in applies_to_lower and len(vlm_evidences) > 1:
            applies = True
        elif "dent" in applies_to_lower and claimed_issue in (IssueType.DENT, IssueType.SCRATCH):
            applies = True
        elif "crack" in applies_to_lower and claimed_issue in (IssueType.CRACK, IssueType.BROKEN_PART, IssueType.MISSING_PART):
            applies = True
        elif "screen" in applies_to_lower and extracted_claim.claim_object_part in (ObjectPart.SCREEN, ObjectPart.KEYBOARD, ObjectPart.TRACKPAD):
            applies = True
        elif "hinge" in applies_to_lower and extracted_claim.claim_object_part in (ObjectPart.HINGE, ObjectPart.LID, ObjectPart.CORNER, ObjectPart.BASE, ObjectPart.PORT, ObjectPart.BODY):
            applies = True
        elif "crushed" in applies_to_lower and claimed_issue in (IssueType.CRUSHED_PACKAGING, IssueType.TORN_PACKAGING):
            applies = True
        elif "water" in applies_to_lower and claimed_issue in (IssueType.WATER_DAMAGE, IssueType.STAIN):
            applies = True
        elif "contents" in applies_to_lower and extracted_claim.claim_object_part in (ObjectPart.CONTENTS, ObjectPart.ITEM):
            applies = True
            
        if applies:
            active_reqs.append(req)

    # Perform standard checks
    if has_wrong_object:
        evidence_standard_met = False
        evidence_standard_met_reason = "The submitted image appears to show the wrong object type."
    elif not candidate_evidences:
        evidence_standard_met = False
        if has_wrong_part:
            evidence_standard_met_reason = "The submitted images show the wrong part of the object."
        elif has_wrong_angle:
            evidence_standard_met_reason = "The image is taken from the wrong angle to assess the claimed part."
        else:
            evidence_standard_met_reason = f"The claimed part '{extracted_claim.claim_object_part.value}' is not clearly visible in the image set."
    elif has_blurry and len(candidate_evidences) == 1 and all(RiskFlag.BLURRY_IMAGE in ev.risk_flags for ev in candidate_evidences):
        evidence_standard_met = False
        evidence_standard_met_reason = "The image is too blurry to reliably verify the damage details."

    # 4. Formulate Decision
    supporting_images = []
    contradicting_images = []
    
    final_issue_type = IssueType.UNKNOWN
    final_object_part = extracted_claim.claim_object_part
    final_severity = Severity.UNKNOWN
    
    # Process visual evidences
    for ev in vlm_evidences:
        part_matches = (ev.object_part == extracted_claim.claim_object_part) or (ev.object_part == ObjectPart.BODY and claim_input.claim_object == "car")
        
        if RiskFlag.WRONG_OBJECT in ev.risk_flags:
            contradicting_images.append(ev.image_id)
            continue
            
        if part_matches:
            # Check if there is damage visible
            if ev.issue_type != IssueType.NONE and ev.issue_type != IssueType.UNKNOWN:
                if is_issue_compatible(extracted_claim.issue_type, ev.issue_type):
                    supporting_images.append(ev.image_id)
                    final_issue_type = ev.issue_type
                    final_severity = ev.severity
                else:
                    # Damage is visible, but of a different type
                    contradicting_images.append(ev.image_id)
                    final_issue_type = ev.issue_type
                    final_severity = ev.severity
            else:
                # Part is visible but no damage is present, contradicts the claim of damage
                if extracted_claim.issue_type not in (IssueType.NONE, IssueType.UNKNOWN):
                    contradicting_images.append(ev.image_id)
                    final_issue_type = IssueType.NONE
                    final_severity = Severity.NONE
        else:
            # Part does not match
            if RiskFlag.WRONG_OBJECT_PART in ev.risk_flags:
                contradicting_images.append(ev.image_id)

    # Decide status
    if supporting_images and evidence_standard_met:
        claim_status = ClaimStatus.SUPPORTED
        supporting_str = ";".join(supporting_images)
        justification = f"The image set supports the claim because the {final_object_part.value} damage ({final_issue_type.value}) is clearly visible in the evidence."
    elif contradicting_images:
        claim_status = ClaimStatus.CONTRADICTED
        supporting_str = ";".join(contradicting_images) if contradicting_images else "none"
        if has_wrong_object:
            justification = "The visual evidence shows a completely different object, contradicting the claim."
        else:
            justification = f"The visual evidence contradicts the claim. The {final_object_part.value} was inspected, but either shows no damage or mismatches the reported issue."
    else:
        claim_status = ClaimStatus.NOT_ENOUGH_INFORMATION
        supporting_str = "none"
        justification = "The submitted images do not provide sufficient or clear visual evidence to confirm or deny the damage."

    # Adjust final outputs
    if claim_status == ClaimStatus.NOT_ENOUGH_INFORMATION:
        final_issue_type = IssueType.UNKNOWN
        final_severity = Severity.UNKNOWN
    elif claim_status == ClaimStatus.CONTRADICTED and final_issue_type == IssueType.UNKNOWN:
        final_issue_type = IssueType.NONE
        final_severity = Severity.NONE

    # 5. Risk Flags Aggregation
    collected_risk_flags = []
    
    # Add injection flags
    collected_risk_flags.extend(injection_flags)
    
    # Add VLM risk flags
    for ev in vlm_evidences:
        collected_risk_flags.extend(ev.risk_flags)
        
    # Check mismatch
    if claim_status == ClaimStatus.CONTRADICTED:
        collected_risk_flags.append(RiskFlag.CLAIM_MISMATCH)
    if has_wrong_object:
        collected_risk_flags.append(RiskFlag.WRONG_OBJECT)
    if has_wrong_part:
        collected_risk_flags.append(RiskFlag.WRONG_OBJECT_PART)

    # =========================================================================
    # RULE: User history can ADD risk flags (e.g. user_history_risk,
    # manual_review_required) but must NEVER override clear visual evidence
    # (i.e. changing a supported/contradicted claim status to not_enough_info
    # solely due to history).
    #
    # Rationale: User history is contextual risk metadata. Empirical image 
    # evidence remains the primary source of truth for the current claim. 
    # Overriding visual truth with past user behavior would introduce false 
    # positives/negatives (e.g. automatically denying a valid claim from a 
    # previously problematic user).
    # =========================================================================
    if user_history:
        # Check history flags
        history_flags_list = [f.strip() for f in user_history.history_flags.split(";") if f.strip()]
        if "user_history_risk" in history_flags_list or user_history.rejected_claim >= 2:
            collected_risk_flags.append(RiskFlag.USER_HISTORY_RISK)
            justification += f" Note: User history indicates past claim risks (past rejections: {user_history.rejected_claim})."
        if "manual_review_required" in history_flags_list:
            collected_risk_flags.append(RiskFlag.MANUAL_REVIEW_REQUIRED)

    # Any significant risk forces a manual review flag
    critical_risks = {
        RiskFlag.POSSIBLE_MANIPULATION,
        RiskFlag.TEXT_INSTRUCTION_PRESENT,
        RiskFlag.WRONG_OBJECT,
        RiskFlag.CLAIM_MISMATCH,
        RiskFlag.USER_HISTORY_RISK,
        RiskFlag.NON_ORIGINAL_IMAGE
    }
    if any(r in collected_risk_flags for r in critical_risks):
        collected_risk_flags.append(RiskFlag.MANUAL_REVIEW_REQUIRED)

    # Convert risk flags to string
    if not collected_risk_flags:
        risk_flags_str = "none"
    else:
        # Pydantic validation handles cleaning, coercing, and joining
        risk_flags_str = ";".join(set(r.value for r in collected_risk_flags))

    # Construct and validate output Pydantic model
    return ClaimOutput(
        user_id=claim_input.user_id,
        image_paths=claim_input.image_paths,
        user_claim=claim_input.user_claim,
        claim_object=claim_input.claim_object,
        evidence_standard_met=evidence_standard_met,
        evidence_standard_met_reason=evidence_standard_met_reason,
        risk_flags=risk_flags_str,
        issue_type=final_issue_type,
        object_part=final_object_part,
        claim_status=claim_status,
        claim_status_justification=justification,
        supporting_image_ids=supporting_str,
        valid_image=True,
        severity=final_severity
    )
