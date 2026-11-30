"""VERIFY_B6 (Р7-VB6b): раскрытие `code_sha` строк реестра T2S3, T2S4, T3S3 против кода: рабочее дерево и версия в `HEAD` (c8e5e81d).
Новая версия `b6_sha.py`: хэши пересчитаны моим кодом по определениям из текста `t2s4/reg.py` (`sha_files`, `sha_obj`), `t2/steps.py` (`code_sha`), `kal/spec.py` (`files_sha`), `t3/eng.py` (`code_sha`);
замыкания — из `code_files()` модулей `spec.py`. Модули авторов не импортируются; реестр, код и данные — только чтение.

Проверки: (1) мой пересчёт хэша на версии `HEAD` воспроизводит registry sha T3S3 (32 из 32) — метод верен; на рабочем дереве даёт другой sha (разница — только `t3s3/spec.py`);
(2) для T2S3/T2S4 версия `HEAD` совпадает с рабочим деревом (`git diff HEAD` пуст), registry sha ≠ HEAD-sha: прежняя версия `chain.py` в git не сохранена (единственный коммит содержит уже правленую);
(3) группы sha в реестре (число, интервал времени, тип: ряд / калибровка), какие файлы замыкания новее первой регистрации (mtime), `code_sha` в мете рядов = sha регистрации (код при счёте = код при регистрации);
(4) `chain.py`: какие модули его импортируют (разбор AST): расчёт ряда (`calc.py`/`fit.py`) — нет; (5) дифф `t3s3/spec.py` HEAD → рабочее дерево — только имена файлов.
Запуск: PYTHONPATH=<корень> python3 -W ignore b6b_sha.py → sha_registry_b6b.csv, sha_groups_b6b.csv, sha_files_b6b.csv, sha_meta_b6b.csv
"""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
M = "models_v2/gl3v"
MSK = "Europe/Moscow"
KL = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")


def read(rel: str, src: str) -> bytes:
    if src == "wt":
        return (ROOT / rel).read_bytes()
    return subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def sha_files(rels, src):
    return hashlib.sha256(b"".join(Path(r).name.encode() + read(r, src) for r in sorted(rels, key=lambda p: Path(p).name))).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def steps_sha(src):
    h = hashlib.sha256()
    for n in ("core", "spec", "ctx", "steps", "level", "search", "ctrl", "rule", "chain", "extras", "store", "report"):
        rel = f"{M}/t2/{n}.py"
        if (ROOT / rel).exists():
            h.update(n.encode() + read(rel, src))
    return h.hexdigest()


def kal_sha(src, names=("pit.py", "spec.py", "calc.py", "evalu.py")):
    return hashlib.sha256("".join(f"{n}:{read(f'{M}/kal/{n}', src).hex()}" for n in sorted(names)).encode()).hexdigest()


F = {
    "T2S4": [f"{M}/t2s4/{n}.py" for n in ("calc", "sel", "reg", "spec", "chain", "diag")],
    "T2S3": [f"{M}/t2s3/spec.py", f"{M}/t2s3/chain.py", f"{M}/t2s4/calc.py", f"{M}/t2s4/sel.py", f"{M}/t2s4/reg.py"],
    "T3S3": [f"{M}/t3s3/spec.py", f"{M}/t3s3/fit.py", f"{M}/t3s3/chain.py", f"{M}/t2s4/sel.py", f"{M}/t2s4/reg.py"],
}


def cur(prefix, src):
    """(sha ряда, sha калибровки) кода префикса в источнике src (wt — рабочее дерево, head — HEAD)."""
    if prefix == "T3S3":
        return sha_obj([sha_files(F[prefix], src), hashlib.sha256(read(f"{M}/t3/eng.py", src)).hexdigest()]), sha_obj([kal_sha(src), sha_files(F[prefix], src)])
    return sha_obj([sha_files(F[prefix], src), steps_sha(src)]), sha_obj([kal_sha(src), sha_files(F[prefix], src)])


R = pd.read_csv(ROOT / "docs/otchety/gl3v/REESTR.csv", dtype=str)
rows = []
for pre in F:
    cw, ch = cur(pre, "wt"), cur(pre, "head")
    sub = R[R["id"].str.startswith(pre + ".")]
    for r in sub.itertuples():
        card = r.id.endswith(".CARD")
        cal = r.id.split(".")[-1] in KL
        i = 1 if cal else 0
        rows.append({"префикс": pre, "kind": r.kind, "id": r.id, "время": r.time, "тип": "карточка" if card else ("калибровка" if cal else "ряд"), "code_sha_реестр": r.code_sha[:12],
                     "sha_рабочее_дерево": None if card else cw[i][:12], "sha_HEAD": None if card else ch[i][:12],
                     "совпал_рабочее_дерево": None if card else r.code_sha == cw[i], "совпал_HEAD": None if card else r.code_sha == ch[i]})
df = pd.DataFrame(rows)
df.to_csv(OUT / "sha_registry_b6b.csv", index=False)
d = df[df["тип"] != "карточка"]
g = d.groupby(["префикс", "тип", "code_sha_реестр", "sha_рабочее_дерево", "sha_HEAD"]).agg(строк=("id", "size"), первая=("время", "min"), последняя=("время", "max"), совпал_wt=("совпал_рабочее_дерево", "sum"), совпал_head=("совпал_HEAD", "sum")).reset_index()
g.to_csv(OUT / "sha_groups_b6b.csv", index=False)
print(g.to_string(index=False))
print("сводка по префиксам (без карточек): строк / совпало с рабочим деревом / совпало с HEAD")
print(d.groupby("префикс").agg(строк=("id", "size"), wt=("совпал_рабочее_дерево", "sum"), head=("совпал_HEAD", "sum")).to_string())

# (2), (3) файлы замыкания: изменён ли против HEAD, mtime, новее ли первой регистрации префикса
reg_first = {p: pd.Timestamp(df[df["префикс"] == p]["время"].min()) for p in F}
reg_last = {p: pd.Timestamp(df[df["префикс"] == p]["время"].max()) for p in F}
fr = []
for p, files in F.items():
    for rel in files + ([f"{M}/t3/eng.py"] if p == "T3S3" else []):
        f = ROOT / rel
        mt = pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").tz_convert(MSK).tz_localize(None)
        same = read(rel, "wt") == read(rel, "head")
        fr.append({"префикс": p, "файл": rel.replace(M + "/", ""), "изменён_против_HEAD": not same, "mtime": mt, "первая_регистрация": reg_first[p], "последняя_регистрация": reg_last[p], "новее_первой_регистрации": bool(mt > reg_first[p]),
                   "новее_последней_регистрации": bool(mt > reg_last[p]), "sha16": hashlib.sha256(read(rel, "wt")).hexdigest()[:16]})
for p in ("T2S3", "T2S4"):  # steps и kal — общие для замыканий (T2S3/T2S4 — steps; все — kal для калибровок)
    for n in ("core", "spec", "ctx", "steps", "level", "search", "ctrl", "rule", "chain", "extras", "store", "report"):
        rel = f"{M}/t2/{n}.py"
        if (ROOT / rel).exists():
            f = ROOT / rel
            mt = pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").tz_convert(MSK).tz_localize(None)
            fr.append({"префикс": p, "файл": f"t2/{n}.py (steps_sha)", "изменён_против_HEAD": read(rel, "wt") != read(rel, "head"), "mtime": mt, "первая_регистрация": reg_first[p], "последняя_регистрация": reg_last[p],
                       "новее_первой_регистрации": bool(mt > reg_first[p]), "новее_последней_регистрации": bool(mt > reg_last[p]), "sha16": hashlib.sha256(read(rel, "wt")).hexdigest()[:16]})
for p in F:
    for n in ("pit", "spec", "calc", "evalu"):
        rel = f"{M}/kal/{n}.py"
        f = ROOT / rel
        mt = pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").tz_convert(MSK).tz_localize(None)
        fr.append({"префикс": p, "файл": f"kal/{n}.py (kal_sha)", "изменён_против_HEAD": read(rel, "wt") != read(rel, "head"), "mtime": mt, "первая_регистрация": reg_first[p], "последняя_регистрация": reg_last[p],
                   "новее_первой_регистрации": bool(mt > reg_first[p]), "новее_последней_регистрации": bool(mt > reg_last[p]), "sha16": hashlib.sha256(read(rel, "wt")).hexdigest()[:16]})
FR = pd.DataFrame(fr)
FR.to_csv(OUT / "sha_files_b6b.csv", index=False)
print(FR[["префикс", "файл", "изменён_против_HEAD", "mtime", "новее_первой_регистрации", "новее_последней_регистрации"]].to_string(index=False))
print("новее первой регистрации:")
print(FR[FR["новее_первой_регистрации"]][["префикс", "файл", "mtime", "первая_регистрация", "последняя_регистрация"]].to_string(index=False))

# (3b) code_sha в мете рядов = sha регистрации ряда
mrows = []
RG = ROOT / "data/regen/gl3v"
reg_sha = {(r.id): r.code_sha for r in R[R["kind"] == "reg"].itertuples()}
metas = {"T2S4." + k: f"U/T2S4/{k}_h22.json" for k in ("D3", "D1", "S1", "Kc")}
metas |= {"T2S3.D6": "U/T2S3/D6_h1_dev.json", "T2S3.R2": "U/T2S3/R2_h1_dev.json", "T2S3.G120": "U/T2S3/G120_h1_dev.json", "T2S3.G120.full": "U/T2S3/G120_h1_add.json", "T2S3.S1": "U/T2S3/S1_h1_dev.json", "T2S3.S1.full": "U/T2S3/S1_h1_add.json"}
metas |= {"T3S3.h5.G250": "T3/T3S3.h5.G250.h5.s42.json", "T3S3.h5.ABL": "T3/T3S3.h5.ABL.h5.s42.json", "T3S3.h5.S1": "T3/T3S3.h5.S1.h5.s42.json", "T3S3.h5.S1.full": "T3/T3S3.h5.S1.full.h5.s42.json"}
for rid, p in metas.items():
    mj = json.loads((RG / p).read_text())
    ms = mj.get("code_sha")
    pre = rid.split(".")[0]
    mrows.append({"id": rid, "мета": p, "code_sha_меты": (ms or "")[:12], "code_sha_реестра(reg)": reg_sha[rid][:12], "мета=реестр": ms == reg_sha[rid], "мета=рабочее_дерево": ms == cur(pre, "wt")[0], "мета=HEAD": ms == cur(pre, "head")[0]})
MR = pd.DataFrame(mrows)
MR.to_csv(OUT / "sha_meta_b6b.csv", index=False)
print(MR.to_string(index=False))

# (4) импорты chain.py (AST) — какие модули пакета его используют
for pre, pk in (("T2S4", "t2s4"), ("T2S3", "t2s3"), ("T3S3", "t3s3")):
    out = {}
    for f in sorted((ROOT / M / pk).glob("*.py")):
        t = ast.parse(f.read_text())
        imp = []
        for n in ast.walk(t):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("models_v2.gl3v") and any(a.name == "chain" for a in n.names):
                imp.append(n.module)
        out[f.name] = bool(imp)
    print(pre, "модули, импортирующие chain:", [k for k, v in out.items() if v], "| не импортируют:", [k for k, v in out.items() if not v])
for pre in ("T2S3",):
    for f in ("t2s3/spec.py",):
        t = ast.parse((ROOT / M / f).read_text())
        print(pre, f, "импорты:", sorted({n.module + "." + a.name for n in ast.walk(t) if isinstance(n, ast.ImportFrom) and n.module and "gl3v" in n.module for a in n.names}))

# (5) дифф t3s3/spec.py HEAD → рабочее дерево
dd = subprocess.run(["git", "diff", "HEAD", "--", f"{M}/t3s3/spec.py"], cwd=ROOT, capture_output=True, text=True).stdout
print(dd)
ch = [l for l in dd.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]
print("измененных строк:", len(ch))
(OUT / "spec_t3s3_diff_b6b.txt").write_text(dd)
