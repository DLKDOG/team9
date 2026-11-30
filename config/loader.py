"""common.yaml + {mode}.yaml 병합."""
from pathlib import Path
import yaml

CFG_DIR = Path(__file__).parent


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(mode: str) -> dict:
    with open(CFG_DIR / "common.yaml") as f:
        common = yaml.safe_load(f)
    with open(CFG_DIR / f"{mode}.yaml") as f:
        env = yaml.safe_load(f)
    cfg = _merge(common, env)
    calib = CFG_DIR / f"calib_{mode}.yaml"           # tools/calibrate_camera.py 결과
    if calib.exists():
        with open(calib) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return cfg
