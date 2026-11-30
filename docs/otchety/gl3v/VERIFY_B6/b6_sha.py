"""VERIFY_B6: раскрытие (119) — у каких строк реестра `code_sha` не совпадает с текущим кодом. Хэши пересчитаны по определениям из текста
`t2s4/reg.py`, `t2/steps.py`, `kal/spec.py`, `t3/eng.py` (реализация своя, модули авторов не импортируются). Реестр только читается."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
M = ROOT / "models_v2/gl3v"
OUT = Path(__file__).parent


def sha_files(files):
    return hashlib.sha256(b"".join(Path(f).name.encode() + Path(f).read_bytes() for f in sorted(files, key=lambda p: Path(p).name))).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def steps_sha():
    h = hashlib.sha256()
    for n in ("core", "spec", "ctx", "steps", "level", "search", "ctrl", "rule", "chain", "extras", "store", "report"):
        f = M / "t2" / f"{n}.py"
        if f.exists():
            h.update(n.encode() + f.read_bytes())
    return h.hexdigest()


def kal_sha(names=("pit.py", "spec.py", "calc.py", "evalu.py")):
    ps = sorted(p for p in (M / "kal").glob("*.py") if p.name in names)
    return hashlib.sha256("".join(f"{p.name}:{p.read_bytes().hex()}" for p in ps).encode()).hexdigest()


s4 = M / "t2s4"
F_S4 = [s4 / n for n in ("calc.py", "sel.py", "reg.py", "spec.py", "chain.py", "diag.py")]
F_S3 = [M / "t2s3/spec.py", M / "t2s3/chain.py", s4 / "calc.py", s4 / "sel.py", s4 / "reg.py"]
F_L3 = [M / "t3s3/spec.py", M / "t3s3/fit.py", M / "t3s3/chain.py", s4 / "sel.py", s4 / "reg.py"]
eng_sha = hashlib.sha256(Path(M / "t3/eng.py").read_bytes()).hexdigest()
CUR = {
    "T2S4": (sha_obj([sha_files(F_S4), steps_sha()]), sha_obj([kal_sha(), sha_files(F_S4)])),
    "T2S3": (sha_obj([sha_files(F_S3), steps_sha()]), sha_obj([kal_sha(), sha_files(F_S3)])),
    "T3S3": (sha_obj([sha_files(F_L3), eng_sha]), sha_obj([kal_sha(), sha_files(F_L3)])),
}
R = pd.read_csv(ROOT / "docs/otchety/gl3v/REESTR.csv", dtype=str)
rows = []
for pre, (cs, cc) in CUR.items():
    sub = R[R["id"].str.startswith(pre + ".")]
    for r in sub.itertuples():
        is_cal = r.id.split(".")[-1] in ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")
        is_card = r.id.endswith(".CARD")
        cur = cc if is_cal else cs
        rows.append({"kind": r.kind, "id": r.id, "время": r.time, "code_sha_реестр": r.code_sha[:12], "code_sha_текущий": ("карточка" if is_card else cur[:12]),
                     "совпал": True if is_card else r.code_sha == cur})
df = pd.DataFrame(rows)
df.to_csv(OUT / "sha_registry.csv", index=False)
print(df.groupby(["code_sha_реестр", "code_sha_текущий", "совпал"]).agg(строк=("id", "size"), первая=("время", "min"), последняя=("время", "max")).to_string())
print({k: v[0][:12] for k, v in CUR.items()}, {k: v[1][:12] for k, v in CUR.items()})
print("steps", steps_sha()[:12])
m = pd.DataFrame([{"файл": str(f.relative_to(ROOT)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()[:16], "mtime": pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").tz_convert("Europe/Moscow").strftime("%d.%m %H:%M:%S")} for f in sorted(set(F_S4 + F_S3 + F_L3))])
m.to_csv(OUT / "sha_files.csv", index=False)
print(m.to_string())
