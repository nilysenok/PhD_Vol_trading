"""INV_P22: структура pkl единицы h22 (только чтение)."""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))
u = pickle.load(open(ROOT / "data/regen/gl3v/T4/T4C8H22.unit_h22_O.pkl", "rb"))
print(type(u), list(u.keys()) if isinstance(u, dict) else "")
for k, v in u.items():
    print(k, type(v), (list(v.keys())[:20] if isinstance(v, dict) else getattr(v, "shape", v if isinstance(v, (int, str, float)) else "")))
