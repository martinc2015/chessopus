"""Five-minute continuation of the already active cumulative adjustment."""
import hashlib
import json
import numpy as np

def load_candidate(model_path):
    path = model_path.with_name("personal_extra_6h05_v1.json")
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "24648b246eff94a1d2c75bdfb99781bec60cd32ca6794936f4ef322f6b0ba3c9":
        raise ValueError("Invalid training continuation")
    return np.asarray(json.loads(raw)["weights"],dtype=float)
