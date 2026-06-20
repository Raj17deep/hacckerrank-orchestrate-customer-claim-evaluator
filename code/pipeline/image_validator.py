from pathlib import Path
from PIL import Image
import logging

logger = logging.getLogger("pipeline.image_validator")

def validate_image_file(image_path_str: str, base_dir: Path) -> bool:
    """
    Validates a single image file.
    Checks if it exists, is not empty or too large, and can be verified by PIL.
    """
    try:
        # Standardize the path
        clean_path = image_path_str.strip().replace("\\", "/")
        img_path = base_dir / clean_path
        if not img_path.exists():
            img_path = base_dir / "dataset" / clean_path
            
        if not img_path.exists():
            logger.error(f"Image path does not exist: {img_path}")
            return False
        
        # Check size (must be > 10 bytes and <= 50MB)
        sz = img_path.stat().st_size
        if sz < 10 or sz > 50 * 1024 * 1024:
            logger.error(f"Image size is unreasonable: {sz} bytes for {img_path}")
            return False
            
        with Image.open(img_path) as img:
            # verify() checks image integrity
            img.verify()
        
        # Re-open to make sure we can load pixels
        with Image.open(img_path) as img:
            img.load()
            
        return True
    except Exception as e:
        logger.error(f"Image validation failed for {image_path_str}: {e}")
        return False

def validate_image_set(image_paths_str: str, base_dir: Path) -> bool:
    """
    Validates all images in a semicolon-separated string.
    Returns True if and only if all listed images are valid.
    """
    if not image_paths_str or str(image_paths_str).strip().lower() in ("none", "nan", ""):
        return False
    paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]
    if not paths:
        return False
    return all(validate_image_file(p, base_dir) for p in paths)
