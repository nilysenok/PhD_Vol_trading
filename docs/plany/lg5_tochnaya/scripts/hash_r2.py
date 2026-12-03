"""Сверка params_sha T3S2.R2 (dev, full) с REESTR.csv. Только чтение; stdlib; без обучения.
Запуск из любой папки: python3 -I docs/plany/lg5_tochnaya/scripts/hash_r2.py
Повторяет models_v2/gl3v/t3s2/spec.py::params_sha для состояния R2 = {feat None, trees None, mcs None, hp common, retr 2}.
Спецификация L4 берётся из метаданных ряда data/regen/gl3v/U/Us.L4.h5.s{42,43,44}.json (ключ spec; только служебный json)."""
import csv, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CARD = ROOT / "docs/otchety/gl3v/T3/S2/S2_CARD.md"
H, SEEDS, BASE = 5, (42, 43, 44), "L4+KL1"


def sha_files(files):  # как spec.sha_files
    return hashlib.sha256(b"".join(Path(f).name.encode() + Path(f).read_bytes() for f in sorted(files))).hexdigest()


specs = [json.load(open(ROOT / f"data/regen/gl3v/U/Us.L4.h5.s{s}.json"))["spec"] for s in SEEDS]
assert specs[0] == specs[1] == specs[2], "spec зёрен различается"
spec = json.loads(json.dumps(specs[0]))
common = json.loads(json.dumps(spec["hp_by_year"]["2022"]))  # state hp == common
spec["hp_by_year"] = {str(y): json.loads(json.dumps(common)) for y in range(2017, 2027)}


def params_sha(k, stage):
    body = {"id": k, "stage": stage, "spec": spec, "names": None, "retrain": 2, "h": H, "seeds": SEEDS, "base": BASE, "card": sha_files([CARD])}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


rows = {}
with open(ROOT / "docs/otchety/gl3v/REESTR.csv", newline="") as f:
    for n, r in enumerate(csv.DictReader(f), start=2):  # номер строки файла: заголовок = 1 (многострочных полей в этих строках нет)
        if r["kind"] == "reg" and r["h"] == "5":
            rows[r["id"]] = (n, r["params_sha"])
ok = True
print("card", sha_files([CARD]), "REESTR", rows["T3S2.CARD"])
for stage, rid, meta in (("dev", "T3S2.R2", "T3S2.R2.h5.s42.json"), ("full", "T3S2.R2.full", "T3S2.R2.full.h5.s42.json")):
    mine, (n, rec) = params_sha("R2", stage), rows[rid]
    print(stage, mine, "REESTR строка", n, "СОВПАЛ" if mine == rec else "НЕ СОВПАЛ")
    ok &= mine == rec
    mp = json.load(open(ROOT / "data/regen/gl3v/T3" / meta))["params_sha"]
    print("  метаданные ряда", mp, "СОВПАЛ" if mp == mine else "НЕ СОВПАЛ")
    ok &= mp == mine
sys.exit(0 if ok else 1)
