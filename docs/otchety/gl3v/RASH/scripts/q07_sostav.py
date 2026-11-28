"""Вопрос 7: состав 17 бумаг — архив / код / табл. 2.1 docx / блок п. 6.1 / слайд 24 / скрипты презентаций, по каждой бумаге.

Все списки берутся из источников заново (не из прежнего SOSTAV_17.csv): ряды (столбец тикера), `common/data.py`, блок Ж-314 п. 6.1–6.2, docx правки_5 (таблица 2.1),
скрипты `create_presentation_v5/v6/v8.py`, `PRES/SLAJD_24.md`, поиск по `models_v2/gl3v/*.py` списков из >= 10 известных тикеров.
Выход: RASH/Q07_SOSTAV_RASHOZHDENIYA.csv (бумага × источник, да/нет) и Q07_SOSTAV_SPISKI.csv (расхождения по парам источников); rc 0 — результат совпал с архивным составом.
"""
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rash_common as C  # noqa: E402

TOK = re.compile(r"\b[A-Z]{4}\b")
KNOWN = set("AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR GAZP ROSN GMKN CHMF NLMK PLZL SNGS".split())
ARCH = sorted(KNOWN - set("GAZP ROSN GMKN CHMF NLMK PLZL SNGS".split()))


def toks(text):
    return sorted({t for t in TOK.findall(text.replace("\\n", " ")) if t in KNOWN})  # литерал «\n» в строках скриптов — перенос


def lines(path, a, b):
    return "\n".join(Path(path).read_text(encoding="utf-8").splitlines()[a - 1:b])


S = {}
# 1. расчёты: столбец тикера рядов
S["ключи FIX (T4C4K, 39 488)"] = sorted(C.read(C.KEYS_FIX, ["date", "ticker"])["ticker"].unique())
for nm in ("har", "xgboost", "lightgbm", "hybrid_adaptive"):
    p = C.ROOT / f"moex_volatility/results/final/data/predictions_walkforward/{nm}_h5_annual.parquet"
    S[f"печатный ряд WF {nm} h5"] = sorted(C.read(p, ["date", "ticker"])["ticker"].unique())
for nm in ("M7-GJRZ-full_h1", "M7-NN3-LSTM-full_h1"):
    S[f"ряд M7 {nm}"] = sorted(C.read(C.R / f"M7/{nm}.parquet", ["date", "ticker"])["ticker"].unique())
# 2. код
data_py = (C.ROOT / "models_v2/gl3v/common/data.py").read_text(encoding="utf-8")
S["код common/data.py TICKERS"] = toks(re.search(r"TICKERS = \((.*?)\)", data_py, re.S).group(1))
# 3. блок
blk = C.ROOT / "docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md"
S["блок Ж-314 п. 6.1 («табл. 2.1»)"] = toks(lines(blk, 302, 302))
S["блок Ж-314 п. 6.2 (слайд 24)"] = toks(lines(blk, 306, 306))
# 4. docx
docx = Path.home() / "Downloads/Диссертация_Лысенок_правки_5.docx"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
if docx.exists():
    root = ET.fromstring(zipfile.ZipFile(docx).read("word/document.xml"))
    best = []
    for tbl in root.iter(W + "tbl"):
        t = toks(" ".join(x.text or "" for x in tbl.iter(W + "t")))
        if len(t) >= 15 and len(t) > len(best):
            best = t
    S["docx правки_5, табл. 2.1"] = best
else:
    print("docx не найден:", docx)
# 5. презентации
pv = C.ROOT / "moex_volatility/scripts"
S["презентация v5"] = toks(lines(pv / "create_presentation_v5.py", 269, 269))
S["презентация v6"] = toks(lines(pv / "create_presentation_v6.py", 362, 363))
S["презентация v8, слайд 6"] = toks(lines(pv / "create_presentation_v8.py", 304, 305))
S["презентация v8, слайд 5 «исключены»"] = toks(lines(pv / "create_presentation_v8.py", 274, 274))
sl = (C.ROOT / "docs/otchety/gl3v/PRES/SLAJD_24.md").read_text(encoding="utf-8")
S["слайд 24 (PRES/SLAJD_24.md, «первоначальное»)"] = toks(sl.split("## Новые числа")[0])
# 6. поиск списков в коде
code_lists = {}
for f in sorted((C.ROOT / "models_v2/gl3v").rglob("*.py")):
    t = set(toks(f.read_text(encoding="utf-8")))
    if len(t) >= 10:
        code_lists[str(f.relative_to(C.ROOT))] = sorted(t)
print("файлы models_v2/gl3v с >= 10 известными тикерами:")
for k, v in code_lists.items():
    print(f"  {k}: {len(v)} {'= архив' if v == ARCH else 'ОТЛИЧАЕТСЯ: +' + ','.join(sorted(set(v) - set(ARCH))) + ' −' + ','.join(sorted(set(ARCH) - set(v)))}")
for k, v in code_lists.items():
    S["код " + k] = v
rows = []
for t in sorted(KNOWN):
    r = {"бумага": t}
    for k, v in S.items():
        if "исключены" in k:
            r[k] = "исключена" if t in v else ""
        else:
            r[k] = "да" if t in v else "нет"
    rows.append(r)
M = pd.DataFrame(rows)
C.write_csv(M, "Q07_SOSTAV_RASHOZHDENIYA.csv")
print(M.to_string(index=False))
pairs = []
ref = "ключи FIX (T4C4K, 39 488)"
for k, v in S.items():
    if "исключены" in k:
        continue
    pairs.append({"источник": k, "бумаг": len(v), "лишние против архива": " ".join(sorted(set(v) - set(S[ref]))), "нет против архива": " ".join(sorted(set(S[ref]) - set(v)))})
P = pd.DataFrame(pairs)
C.write_csv(P, "Q07_SOSTAV_SPISKI.csv")
print(P.to_string(index=False))
fails = []
if S[ref] != ARCH:
    fails.append("ключи FIX ≠ архивный состав")
for k in ("код common/data.py TICKERS", "блок Ж-314 п. 6.1 («табл. 2.1»)", "презентация v5", "презентация v6") + tuple(k for k in S if k.startswith("печатный") or k.startswith("ряд M7")):
    if S[k] != ARCH:
        fails.append(f"{k} ≠ архив")
for k in ("слайд 24 (PRES/SLAJD_24.md, «первоначальное»)", "презентация v8, слайд 6", "docx правки_5, табл. 2.1"):
    if k in S and S[k] == ARCH:
        fails.append(f"{k} неожиданно = архив")
print("FAIL " + "; ".join(fails) if fails else "OK: расчёты, код, блок п. 6.1, v5, v6 = архивные 17; слайд 24, v8 слайд 6 и docx 2.1 отличаются (см. Q07_SOSTAV_SPISKI.csv)")
sys.exit(1 if fails else 0)
