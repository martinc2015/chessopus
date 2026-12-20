"""Cumulative continuation of the same residual; don't sum it twice."""
import hashlib
import json
import numpy as np

def load_candidate(model_path):
    path = model_path.with_name("personal_extra_6h_v1.json")
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "7b6b696139b627a48ad843f79c11e51fcb178b4068c3deb66ce8a44ead657812":
        raise ValueError("Invalid six-hour training artifact")
    return np.asarray(json.loads(raw)["weights"],dtype=float)
