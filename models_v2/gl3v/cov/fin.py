"""Итоговые материалы для матрицы (Р4-COV2): гибрид цикла 4, DM и гипотезы из STAT/FINAL*, вердикты независимых проверок, отложенная проверка.

Все пути — файлы из снимка `src.FINAL` (sha при --write). Статистика — из `FINAL_ZH1.csv` / `FINAL_ZH5.csv`, а не из `DM_TEKUSHCHIE.csv` (толкования (59), (65), (66)).
"""

from __future__ import annotations

import re

from . import src

DM_FILE = f"{src.OT}/STAT/FINAL_ZH1.csv"  # девять основных DM (Ж1), Холм m = 9
HYP_FILE = f"{src.OT}/STAT/FINAL_ZH5.csv"  # проверка всех гипотез (Ж5)
C4_FILE = f"{src.OT}/T4/C4/C4_FULL.md"  # цикл 4 гибрида: итог на full, шкала О
OTL_FILE = f"{src.OT}/PROTOKOL_OTLOZH.md"
V4B_FILE, V4_FILE = f"{src.OT}/VERIFY_R4B.md", f"{src.OT}/VERIFY_R4.md"
CONFIRMED = "подтверждена по принятому критерию"
PARTIAL = "подтверждена частично"


C7_FILE = f"{src.OT}/T4/C7/C7_FULL.md"  # цикл 7 гибрида: итог на full; h = 5 с выпуска FIX R7 ((109)) — C7 ANC, принят на dev
VERIFY_R7_FILE = f"{src.OT}/VERIFY_R7.md"


def hybrid_c4(root, h: int) -> tuple:
    """(М17 гибрида шкалы О, принято ступеней, 'резерв = <модель>' или '') по `C4_FULL.md`; h = 5 — по `C7_FULL.md` («принято на dev: ступень …»); не нашли строку «Итог» — отказ."""
    path = C7_FILE if h == 5 else C4_FILE
    parts = re.split(r"^## h = (\d+)\s*$", src.text(root, path), flags=re.M)
    body = dict(zip(parts[1::2], parts[2::2])).get(str(h))
    m = re.search(r"\*\*Итог\.\*\*(.*)", body or "")
    v = re.search(r"М17 full шкалы О ([0-9]+\.[0-9]+)", m.group(1)) if m else None
    if not v:
        raise SystemExit(f"ОТКАЗ: {path}: h = {h}: нет строки «Итог» с «М17 full шкалы О»")
    res = re.search(r"\*\*резерв = ([^\s(*]+)", m.group(1))
    return float(v.group(1)), int("принята цепочка" in m.group(1) or "принято на dev: ступень" in m.group(1)), (f"резерв = {res.group(1)}" if res else "")


def hybrid_h5_verified(root) -> bool:
    """Независимая проверка итога h5 (C7 ANC, (106)): `VERIFY_R7.md` называет `T4C7H5` и «воспроизведено»; файла нет — не проверен."""
    try:
        t = src.text(root, VERIFY_R7_FILE)
    except (OSError, SystemExit):
        return False
    return "T4C7H5" in t and "воспроизведено" in t and "не воспроизведено" not in t


def dm_main(root) -> list:
    """Девять основных сравнений (family main, window full) из FINAL_ZH1.csv; не девять — отказ."""
    rs = [r for r in src.rows(root, DM_FILE) if r["family"] == "main" and r["window"] == "full"]
    if len(rs) != 9:
        raise SystemExit(f"ОТКАЗ: {DM_FILE}: основных сравнений full {len(rs)}, нужно 9")
    return rs


def dm_text(rs: list, model: str, h: int) -> tuple:
    """(текст «гибрид против <модель>», подтверждено 1/0) по строке FINAL_ZH1.csv; у резерва — «справочно»."""
    sel = [r for r in rs if int(r["h"]) == h and r["base"].startswith(model + ":")]
    if len(sel) != 1:
        raise SystemExit(f"ОТКАЗ: {DM_FILE}: для {model} h={h} строк {len(sel)}, нужна одна")
    r = sel[0]
    p = lambda x: f"{float(x):.3f}".replace(".", ",")
    ref = f" (резерв; справочно p Холма {p(r['p_holm'])})" if r["reserve"] == "да" else f" (p Холма {p(r['p_holm'])}; p бутстрапа {p(r['p_boot'])})"
    return f"гибрид против {model}: {r['status']}{ref}", int(r["status"] == CONFIRMED)


def hypotheses(root) -> list:
    """Строки H1.1–H1.3 (модель против первоначальной, full) из FINAL_ZH5.csv: девять (гипотеза × h)."""
    rs = [r for r in src.rows(root, HYP_FILE) if r["window"] == "full" and r["Гипотеза"][:5] in ("H1.1:", "H1.2:", "H1.3:")]
    if len(rs) != 9:
        raise SystemExit(f"ОТКАЗ: {HYP_FILE}: строк H1.1–H1.3 full {len(rs)}, нужно 9")
    return rs


def verdicts(root) -> dict:
    """Ключ таблицы → (вердикт, ссылка) по таблице вердиктов VERIFY_R4B.md: «воспроизведено» целиком или «частично» (есть «не проверено»)."""
    out = {}
    for ln in src.text(root, V4B_FILE).splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) != 3 or not c[0].isdigit():
            continue
        keys = re.findall(r"TAB_ITOG_(\d\.\d+)", c[1]) + re.findall(r"\bтабл\. ((?:\d\.\d+)(?:/\d\.\d+)*)", c[1])
        full = "**воспроизведено**" in c[2] and "не проверено" not in c[2]
        for k in [x for g in keys for x in g.split("/")]:
            out[k] = ("воспроизведено" if full else "частично", f"VERIFY_R4B п. {c[0]}")
    return out


def hybrid_h1_verified(root) -> bool:
    """VERIFY_R4.md п. 1: «Гибрид h1 full, шкала О» — «воспроизведено»."""
    return any(ln.startswith("| 1 | Гибрид h1 full") and "**воспроизведено**" in ln for ln in src.text(root, V4_FILE).splitlines())


def deferred_done(root) -> bool:
    """Отложенная проверка исполнена? Протокол v2 называет себя «документ, не исполнение» — пока эта фраза в нём, нет."""
    return "документ, не исполнение" not in src.text(root, OTL_FILE)
