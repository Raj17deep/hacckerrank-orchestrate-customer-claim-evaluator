import pandas as pd
from pathlib import Path
from typing import List, Dict
from .schema import ClaimInput, UserHistory, EvidenceRequirement

def load_claims(csv_path: Path) -> List[ClaimInput]:
    """Loads claims from CSV file."""
    df = pd.read_csv(csv_path)
    claims = []
    for _, row in df.iterrows():
        claims.append(ClaimInput(
            user_id=str(row["user_id"]),
            image_paths=str(row["image_paths"]),
            user_claim=str(row["user_claim"]),
            claim_object=str(row["claim_object"])
        ))
    return claims

def load_user_history(csv_path: Path) -> Dict[str, UserHistory]:
    """Loads user history records mapped by user_id."""
    df = pd.read_csv(csv_path)
    history = {}
    for _, row in df.iterrows():
        uid = str(row["user_id"])
        # Handle possible null values
        history_flags = str(row["history_flags"]) if pd.notna(row["history_flags"]) else "none"
        history_summary = str(row["history_summary"]) if pd.notna(row["history_summary"]) else ""
        history[uid] = UserHistory(
            user_id=uid,
            past_claim_count=int(row["past_claim_count"]),
            accept_claim=int(row["accept_claim"]),
            manual_review_claim=int(row["manual_review_claim"]),
            rejected_claim=int(row["rejected_claim"]),
            last_90_days_claim_count=int(row["last_90_days_claim_count"]),
            history_flags=history_flags,
            history_summary=history_summary
        )
    return history

def load_evidence_requirements(csv_path: Path) -> List[EvidenceRequirement]:
    """Loads minimum evidence requirements."""
    df = pd.read_csv(csv_path)
    reqs = []
    for _, row in df.iterrows():
        reqs.append(EvidenceRequirement(
            requirement_id=str(row["requirement_id"]),
            claim_object=str(row["claim_object"]),
            applies_to=str(row["applies_to"]),
            minimum_image_evidence=str(row["minimum_image_evidence"])
        ))
    return reqs
