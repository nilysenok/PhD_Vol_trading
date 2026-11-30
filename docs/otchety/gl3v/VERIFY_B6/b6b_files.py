"""VERIFY_B6 (Р7-VB6b), G1–G3, G5: файлы T3S3 после переименования.

(1) какие старые скрипты `b6_*.py` читают несуществующие имена (статический разбор строковых путей: шаблон → подстановка зёрен → существует ли файл);
(2) 8 переименованных JSON T3S3 побайтно равны версии в `HEAD` под старым именем (`git show HEAD:<старый путь>`); `B_control.json` не менялся;
(3) sha256 рядов (S1 T3S3, Kc, S1 T2S3) против значений, записанных в `VERIFY_B6.md` 29.11 12:48; mtime ряда раньше строки `res` реестра;
(4) соответствие «старое имя → новое имя» и наличие всех 8 рядов.
Только чтение. Запуск: PYTHONPATH=<корень> python3 -W ignore b6b_files.py → files_b6b.csv, scripts_b6b.csv
"""
import hashlib
import re
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).parent
T3 = ROOT / "data/regen/gl3v/T3"
RG = ROOT / "data/regen/gl3v"
MSK = "Europe/Moscow"

# ---- (1) старые скрипты: пути-литералы
pat = re.compile(r"""f?["']((?:U/|T3/|T2/)?[A-Za-z0-9_\-./{}\[\]]*(?:T3S3|T3S2|T2S3|T2S4|T2-FULL|K3|Kc|S1|G120|D6|R2)[A-Za-z0-9_\-./{}\[\]]*\.(?:parquet|json))["']""")
rows = []
for f in sorted(OUT.glob("b6_*.py")):
    txt = f.read_text()
    paths = sorted(set(pat.findall(txt)))
    for p in paths:
        if "{s}" in p:  # параметр {s} — зерно (42–44) или этап (dev/add): считаем, что шаблон «есть», если существует хотя бы одна подстановка
            cands = [p.replace("{s}", str(s)) for s in (42, 43, 44)] + [p.replace("{s}", s) for s in ("dev", "add")]
        elif "{nm}" in p:
            cands = [p.replace("{nm}", n) for n in ("D6", "R2", "G120")]
        else:
            cands = [p]
        cands = [c for c in cands if "{" not in c and c.startswith(("U/", "T3/", "T2/"))]
        if cands:
            ex = [c for c in cands if (RG / c).exists()]
            rows.append({"скрипт": f.name, "читает_шаблон": p, "подстановок": len(cands), "существует": len(ex), "файл_есть": bool(ex)})
# отдельно: b6_lgb читает json без префикса
for f in sorted(OUT.glob("b6_*.py")):
    for m in re.findall(r"data/regen/gl3v/(T3/T3S3[A-Za-z0-9_.\-]*\.json)", f.read_text()):
        rows.append({"скрипт": f.name, "читает_шаблон": m, "подстановок": 1, "существует": int((RG / m).exists()), "файл_есть": (RG / m).exists()})
sc = pd.DataFrame(rows).drop_duplicates()
sc.to_csv(OUT / "scripts_b6b.csv", index=False)
print(sc.groupby(["скрипт", "файл_есть"]).size().unstack(fill_value=0).to_string())
print(sc[~sc["файл_есть"]].to_string(index=False))

# ---- (2) JSON против HEAD
ren = []
for k, olds in (("ABL", ("dev.s42", "dev.s43", "dev.s44")), ("G250", ("dev.s42", "dev.s43", "dev.s44")), ("S1", ("dev.s42", "add.s42"))):
    for o in olds:
        st, sd = o.split(".")
        new = f"T3S3.h5.{k}." + ("full." if st == "add" else "") + f"h5.{sd}"
        ren.append((f"data/regen/gl3v/T3/T3S3.h5.{k}.{o}.json", f"data/regen/gl3v/T3/{new}.json", f"data/regen/gl3v/T3/{new}.parquet"))
res = []
for old, new, pq in ren:
    head = subprocess.run(["git", "show", f"HEAD:{old}"], cwd=ROOT, capture_output=True).stdout
    cur = (ROOT / new).read_bytes()
    res.append({"старое_имя": Path(old).name, "новое_имя": Path(new).name, "json_байт_HEAD": len(head), "json_байт_сейчас": len(cur), "json_побайтно_равен_HEAD": head == cur, "sha256_json": hashlib.sha256(cur).hexdigest()[:16],
                "старое_имя_существует": (ROOT / old).exists(), "parquet_есть": (ROOT / pq).exists()})
# B_control
bc = "data/regen/gl3v/T3/T3S3.h5.B_control.json"
head = subprocess.run(["git", "show", f"HEAD:{bc}"], cwd=ROOT, capture_output=True).stdout
res.append({"старое_имя": "T3S3.h5.B_control.json", "новое_имя": "(без переименования)", "json_байт_HEAD": len(head), "json_байт_сейчас": (ROOT / bc).stat().st_size, "json_побайтно_равен_HEAD": head == (ROOT / bc).read_bytes(),
            "sha256_json": hashlib.sha256((ROOT / bc).read_bytes()).hexdigest()[:16], "старое_имя_существует": True, "parquet_есть": True})
df = pd.DataFrame(res)
df.to_csv(OUT / "files_b6b.csv", index=False)
print(df.to_string(index=False))
print("JSON совпали с HEAD:", int(df["json_побайтно_равен_HEAD"].sum()), "из", len(df))

# ---- (3) sha256 рядов и mtime против времени res реестра
REC = {  # из VERIFY_B6.md (таблица «Объекты проверки», 29.11 12:48)
    "T3S3.h5.S1.h5.s42.parquet (dev)": ("T3/T3S3.h5.S1.h5.s42.parquet", "b006d06170ef7af27bbae4b7cd5c5671a2ee0fb348e04e02aa8f0d673241aab9"),
    "T3S3.h5.S1.full.h5.s42.parquet (add)": ("T3/T3S3.h5.S1.full.h5.s42.parquet", "2f12adce830fd5a09a4c734013c8a26c12365c3fde8e5ed6addf85bcf4406d5f"),
    "U/T2S4/Kc_h22_s42.parquet": ("U/T2S4/Kc_h22_s42.parquet", "a66a8becd0f23ad631266356e944656ea5b77bfe73aa6b36371eb7dbaf2228a3"),
    "U/T2S3/S1_h1_dev_s42.parquet": ("U/T2S3/S1_h1_dev_s42.parquet", "fb1bfe4f9f0c148153a998153acb4f0ba5d47e1933c64b1bbca0a46d13045ef5"),
    "U/T2S3/S1_h1_add_s42.parquet": ("U/T2S3/S1_h1_add_s42.parquet", "405fde5c4414fb0e603a3d81e2a0d5aaed3f18773bbe3babb3bee23862e7ff33"),
}
R = pd.read_csv(ROOT / "docs/otchety/gl3v/REESTR.csv", dtype=str)
ts = {"T3/T3S3.h5.S1.h5.s42.parquet": "T3S3.h5.S1", "T3/T3S3.h5.S1.full.h5.s42.parquet": "T3S3.h5.S1.full", "U/T2S4/Kc_h22_s42.parquet": "T2S4.Kc", "U/T2S3/S1_h1_dev_s42.parquet": "T2S3.S1",
      "U/T2S3/S1_h1_add_s42.parquet": "T2S3.S1.full"}
sh = []
for name, (p, rec) in REC.items():
    f = RG / p
    cur = hashlib.sha256(f.read_bytes()).hexdigest()
    mt = pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").tz_convert(MSK).tz_localize(None)
    rid = ts[p]
    rr = R[(R["id"] == rid) & (R["kind"] == "res")]
    t_res = pd.Timestamp(rr["time"].iloc[0]) if len(rr) else pd.NaT
    sh.append({"ряд": name, "sha256_сейчас": cur, "sha256_29.11_12:48": rec, "совпал": cur == rec, "mtime_ряда": mt, "id_реестра": rid, "время_res": t_res, "ряд_раньше_res": bool(mt <= t_res) if pd.notna(t_res) else None})
shd = pd.DataFrame(sh)
shd.to_csv(OUT / "sha256_series_b6b.csv", index=False)
print(shd.drop(columns=["sha256_сейчас", "sha256_29.11_12:48"]).to_string(index=False))
# все 8 рядов T3S3: mtime против res
rows8 = []
for old, new, pq in ren:
    k = Path(old).name.split(".")[2]
    stg = "add" if ".add." in old else "dev"
    rid = f"T3S3.h5.{k}" + (".full" if stg == "add" else "")
    f = ROOT / pq
    mt = pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").tz_convert(MSK).tz_localize(None)
    rr = R[(R["id"] == rid) & (R["kind"] == "res")]
    rg = R[(R["id"] == rid) & (R["kind"] == "reg")]
    rows8.append({"ряд": f.name, "mtime": mt, "reg": pd.Timestamp(rg["time"].iloc[0]), "res": pd.Timestamp(rr["time"].iloc[0]), "после_reg": bool(mt >= pd.Timestamp(rg["time"].iloc[0])), "до_res": bool(mt <= pd.Timestamp(rr["time"].iloc[0])),
                  "sha256_16": hashlib.sha256(f.read_bytes()).hexdigest()[:16]})
d8 = pd.DataFrame(rows8)
d8.to_csv(OUT / "t3s3_mtime_b6b.csv", index=False)
print(d8.to_string(index=False))

# ---- (5) `series_sha` решений авторов (записан при решении: sha256 имён и байтов рядов ступени, имена — старые) против текущих файлов
import json  # noqa: E402


def sha_named(pairs):
    """sha256(имя + байты) по именам в порядке сортировки — определение `reg.sha_files` (читалось в `t2s4/reg.py`)."""
    return hashlib.sha256(b"".join(n.encode() + b for n, b in sorted(pairs, key=lambda t: t[0]))).hexdigest()


ser = []
DOC = ROOT / "docs/otchety/gl3v"
for pre, p, mk in (("T2S3", "T2/S3/decisions.json", lambda x: [(f"{x['id']}_h1_dev_s{s}.parquet", RG / f"U/T2S3/{x['id']}_h1_dev_s{s}.parquet") for s in x["cfg"]["seeds"]]),
                   ("T2S4", "T2/S4/decisions.json", lambda x: [(f"{x['id']}_h22_s{s}.parquet", RG / f"U/T2S4/{x['id']}_h22_s{s}.parquet") for s in x["cfg"]["seeds"]]),
                   ("T3S3", "T3/S3/S3_DECISIONS.json", lambda x: [(f"T3S3.h5.{x['id']}.dev.s{s}.parquet", T3 / f"T3S3.h5.{x['id']}.h5.s{s}.parquet") for s in x["cfg"]["seeds"]])):
    for x in json.loads((DOC / p).read_text())["decisions"]:
        pairs = [(name, f.read_bytes()) for name, f in mk(x)]  # у T3S3 имя в хэше — старое (на момент решения), байты — из переименованного файла
        ser.append({"ступень": f"{pre}.{x['id']}", "файлов": len(pairs), "series_sha_решения": x["series_sha"][:16], "series_sha_пересчёт": sha_named(pairs)[:16], "совпал": sha_named(pairs) == x["series_sha"], "время_решения": x["time"]})
sd = pd.DataFrame(ser)
sd.to_csv(OUT / "series_sha_b6b.csv", index=False)
print(sd.to_string(index=False))
print("series_sha совпал:", int(sd["совпал"].sum()), "из", len(sd))
