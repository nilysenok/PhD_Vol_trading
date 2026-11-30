"""VERIFY_S7B (G9): code_sha строк реестра T2S5, T3S4, T1-S7 против текущего кода (формулы повторены своим кодом по `case.py`, `t2s4/reg.py`, `t2/steps.py`, `t3/eng.py`, `kal/spec.py`, `t1s7/spec.py`);
время изменения файлов против времён регистрации. Запуск: python3 -W ignore vsha.py -> sha_s7b.csv, sha_files_s7b.csv"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
G = ROOT / "models_v2/gl3v"
R = pd.read_csv(ROOT / "docs/otchety/gl3v/REESTR.csv", dtype=str, keep_default_na=False)


def sha_files(files):
    return hashlib.sha256(b"".join(Path(f).name.encode() + Path(f).read_bytes() for f in sorted(files, key=lambda p: Path(p).name))).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def steps_sha():
    h = hashlib.sha256()
    for n in ("core", "spec", "ctx", "steps", "level", "search", "ctrl", "rule", "chain", "extras", "store", "report"):
        f = G / "t2" / f"{n}.py"
        if f.exists():
            h.update(n.encode() + f.read_bytes())
    return h.hexdigest()


def kal_files_sha(names):
    paths = sorted(p for p in (G / "kal").glob("*.py") if p.name in names)
    return hashlib.sha256("".join(f"{p.name}:{p.read_bytes().hex()}" for p in paths).encode()).hexdigest()


T2 = (G / "t2s5/case.py", G / "t2s5/spec.py", G / "t2s5/calc.py", G / "t2s5/lad.py", G / "t2s4/sel.py", G / "t2s4/reg.py")
T3 = (G / "t3s4/spec.py", G / "t3s4/fit.py", G / "t2s5/case.py", G / "t2s5/lad.py", G / "t2s4/sel.py", G / "t2s4/reg.py")
KAL = ("pit.py", "spec.py", "calc.py", "evalu.py")
eng_sha = hashlib.sha256((G / "t3/eng.py").read_bytes()).hexdigest()
CUR = {
    "T2S5": {"series": sha_obj([sha_files(T2), steps_sha()]), "cal": sha_obj([kal_files_sha(KAL), sha_files(T2)])},
    "T3S4": {"series": sha_obj([sha_files(T3), eng_sha]), "cal": sha_obj([kal_files_sha(KAL), sha_files(T3)])},
}
EXT = ("t1/engine.py", "t1/feat.py", "t1/fit.py", "t1s/s_calc.py", "t1s/s_tables.py", "t1s2/s2_calc.py", "t1s2/s2_tables.py", "t1s3/s3_calc.py", "t1s4/s4_tables.py", "t1s5/calc.py",
       "kal/calc.py", "kal/pit.py", "kal/evalu.py", "kal/spec.py", "common/data.py", "common/wf.py", "common/m17.py", "common/m17_table.py", "common/evalq.py", "stat/boot.py", "stat/core.py", "stat/series.py")
h = hashlib.sha256("".join(f"{n}:{(G / 't1s7' / n).read_bytes().hex()}" for n in ("spec.py", "calc.py", "tables.py", "run.py")).encode())
for n in EXT:
    h.update(f"{n}:".encode() + (G / n).read_bytes())
CUR["T1-S7"] = {"series": h.hexdigest(), "cal": h.hexdigest()}

rows = []
for pref in ("T2S5", "T3S4", "T1-S7"):
    d = R[R["id"].str.startswith(pref + ".") | R["id"].str.startswith(pref + "-")]
    d = d.assign(t=pd.to_datetime(d["time"]))
    for (kind, code), g in d.groupby(["kind", "code_sha"]):
        ids = g["id"]
        cal = bool(ids.str.contains(r"\.KL\d", regex=True).any() and not ids.str.contains(r"\.full$").any() and ids.str.contains(r"\.KL").all())
        rows.append({"префикс": pref, "вид": kind, "code_sha": code[:12], "строк": len(g), "первая": str(g["t"].min()), "последняя": str(g["t"].max()),
                     "равен_текущему_сер": code == CUR[pref]["series"], "равен_текущему_кал": code == CUR[pref]["cal"], "только_КЛ": cal, "пример": ids.iloc[0]})
T = pd.DataFrame(rows).sort_values(["префикс", "вид", "первая"])
T.to_csv(HERE / "sha_s7b.csv", index=False)
pd.set_option("display.width", 250)
print({k: {a: b[:12] for a, b in v.items()} for k, v in CUR.items()})
print(T.to_string())

# время правок файлов против времён регистрации
F = []
reg_last = {p: pd.to_datetime(R[(R["kind"] == "reg") & (R["id"].str.startswith(p + ".") | R["id"].str.startswith(p + "-"))]["time"]).max() for p in ("T2S5", "T3S4", "T1-S7")}
reg_first = {p: pd.to_datetime(R[(R["kind"] == "reg") & (R["id"].str.startswith(p + ".") | R["id"].str.startswith(p + "-"))]["time"]).min() for p in ("T2S5", "T3S4", "T1-S7")}
for p, files in (("T2S5", list(T2) + [G / "t2s5/rep.py", G / "t2s5/report.py", G / "t2s5/run.py", G / "t2s5/cli.py"]), ("T3S4", list(T3) + [G / "t3s4/report.py", G / "t3s4/run.py"]),
                 ("T1-S7", [G / "t1s7" / n for n in ("spec.py", "calc.py", "tables.py", "run.py")])):
    for f in files:
        mt = datetime.fromtimestamp(f.stat().st_mtime)
        F.append({"префикс": p, "файл": str(f.relative_to(ROOT)), "mtime": str(mt)[:19], "в_формуле_code_sha": f.name != "rep.py" and f.name not in ("report.py", "run.py", "cli.py") or p == "T1-S7",
                  "после_первой_рег": mt > reg_first[p].to_pydatetime(), "после_последней_рег": mt > reg_last[p].to_pydatetime(), "первая_рег": str(reg_first[p]), "последняя_рег": str(reg_last[p])})
FF = pd.DataFrame(F)
FF.to_csv(HERE / "sha_files_s7b.csv", index=False)
print(FF.to_string())
