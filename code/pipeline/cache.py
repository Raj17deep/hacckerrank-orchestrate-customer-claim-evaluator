import diskcache
import hashlib
from pathlib import Path
from typing import Any, Optional

class PipelineCache:
    def __init__(self, cache_dir: Optional[str] = None):
        if cache_dir is None:
            # Locate the cache directory relative to this file inside the workspace
            cache_dir = str(Path(__file__).parent.parent / ".cache")
        self.cache = diskcache.Cache(cache_dir)

    def _compute_key(self, case_id: str, image_hash: str, claim_text_hash: str, model_version: str) -> str:
        raw_key = f"{case_id}:{image_hash}:{claim_text_hash}:{model_version}"
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def get(self, case_id: str, image_hash: str, claim_text_hash: str, model_version: str) -> Optional[Any]:
        key = self._compute_key(case_id, image_hash, claim_text_hash, model_version)
        return self.cache.get(key)

    def set(self, case_id: str, image_hash: str, claim_text_hash: str, model_version: str, value: Any):
        key = self._compute_key(case_id, image_hash, claim_text_hash, model_version)
        self.cache.set(key, value)

    def close(self):
        self.cache.close()
