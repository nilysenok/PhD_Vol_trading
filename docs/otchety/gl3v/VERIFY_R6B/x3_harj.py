"""Р5-VER6B: под подписью HAR-J в таблицах 3.1, 3.4, 3.5, 3.6 и рисунках 3.1, 3.2, 3.4, 3.5, 3.6 нет контроля HAR-RV (101), (107).
Тексты файлов (csv и md) не содержат id ролей «контроль HAR-RV» манифеста; HAR-J h1, h5 в них — версии со скачками (T1S4.h1.R1, T1S4.h5.Cjfe) и точная FINAL.
Состав рядов (регрессия разности на ln J) — прежняя проверка VERIFY_R6/w7_harj.py, манифест FIX с тех пор не менялся (sha ниже).
Запуск: python3 -W ignore x3_harj.py"""
import hashlib
import re
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

CTRL = [v["series_id"] for h in (1, 5, 22) for v in C.FIX[h]["versions"] if v["role"].startswith("extra:контроль HAR-RV")]
OK = {C.rec(h, "HAR-J")["series_id"] for h in (1, 5, 22)} | {C.exact(h, "HAR-J")["series_id"] for h in (1, 5, 22)}
print("роли «контроль HAR-RV»:", CTRL, "| допустимые id HAR-J:", sorted(OK))
files = [C.TAB / f"TAB_ITOG_3.{n}.{e}" for n in (1, 4, 5, 6) for e in ("csv", "md")] + [C.FIG / f"FIG_ITOG_3.{n}.csv" for n in (1, 2, 4, 5, 6)]
bad = ok = 0
for f in files:
    t = f.read_text(encoding="utf-8")
    hc = sum(len(re.findall(re.escape(i) + r"(?![\w.])", t)) for i in CTRL)
    ho = sum(len(re.findall(re.escape(i) + r"(?![\w.])", t)) for i in OK)
    bad += hc
    ok += ho
    print(f"  {f.name:22s} контролей HAR-RV: {hc}; допустимых id: {ho}")
print(f"файлов {len(files)}; упоминаний контролей HAR-RV: {bad}; допустимых id: {ok}")
import pickle  # noqa: E402

import x1_build as B  # noqa: E402

s19, full = pickle.load(open(H / "x1_result.pkl", "rb"))
print("числа в таблицах — это ряд со скачками, а не HAR-RV: срез 2019 / М17 full (общие ключи) рекомендованной и контролей")
for h, sid in ((1, "T1S2.R1"), (1, "T1S.S1"), (5, "T1-U5-K6x0")):
    v = C.ver(h, sid)
    sc = B.slice19(*C.load_ver(v))[0]
    fm = C.m17(C.loss_frame(*C.load_ver(v)))
    print(f"   h{h} контроль {sid}: срез 2019 {sc:.4f} (HAR-J таблиц {s19[('HAR-J', h)][0]:.4f}); М17 full на своих ключах {fm:.6f} (HAR-J рекомендованная на своих ключах {full[('HAR-J', h)]['own_m17']:.6f})")
    if abs(sc - s19[("HAR-J", h)][0]) < 5e-5 and abs(fm - full[("HAR-J", h)]["own_m17"]) < 5e-6:
        print("   ВНИМАНИЕ: контроль совпал с HAR-J таблицы")
        bad += 1
for h in (1, 5, 22):
    print(f"FIX_h{h}.json sha256", hashlib.sha256((C.OT / f"FIX/FIX_h{h}.json").read_bytes()).hexdigest()[:16])
sys.exit(1 if bad else 0)
