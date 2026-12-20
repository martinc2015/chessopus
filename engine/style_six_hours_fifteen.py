"""Ten-minute continuation of the cumulative style adjustment."""
import hashlib
import json
import numpy as np

def load_candidate(model_path):
    path = model_path.with_name("personal_extra_6h15_v1.json")
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "57889250afa817bf63e6aa80f99f95235064723b25b3c616d3b8b8aaba30d18f":
        raise ValueError("Invalid training continuation")
    return np.asarray(json.loads(raw)["weights"],dtype=float)
