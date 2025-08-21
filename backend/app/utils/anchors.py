import re
import hashlib


def slugify_title(title: str) -> str:
    """Generate an anchor slug from title."""
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff\s_-]", "", s)
    s = re.sub(r"\s+", "-", s)
    if not s:
        s = "section"
    return s


def generate_chunk_id(seed: str) -> str:
    h = hashlib.md5(seed.encode("utf-8")).hexdigest()[:24]
    return f"chunk-{h}"


