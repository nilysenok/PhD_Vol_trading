"""Сверка params_sha UPR8.LG5.GF175 (хэш объявления LCfg) с REESTR.csv. Только чтение; stdlib.
Поля LCfg — models_v2/gl3v/upr8/gbm.py:44–52; asdict(LCfg(...)) воспроизведён словарём (sort_keys делает порядок несущественным)."""
import csv, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
cfg = {"n": 175, "train": "fit", "refit": 2, "cols": "F15", "seeds": (42, 43, 44), "topk": None, "leaves": None}
mine = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
with open(ROOT / "docs/otchety/gl3v/REESTR.csv", newline="") as f:
    for n, r in enumerate(csv.DictReader(f), start=2):
        if r["id"] == "UPR8.LG5.GF175" and r["kind"] == "reg":
            print(mine, "REESTR строка", n, "СОВПАЛ" if mine == r["params_sha"] else "НЕ СОВПАЛ")
            sys.exit(0 if mine == r["params_sha"] else 1)
print("строка не найдена")
sys.exit(2)
