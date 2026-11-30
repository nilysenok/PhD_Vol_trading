"""Итоговые материалы для матрицы (Р4-COV2): гибрид цикла 4, DM и гипотезы из STAT/FINAL*, вердикты независимых проверок, отложенная проверка.

Все пути — файлы из снимка `src.FINAL` (sha при --write). Статистика — из `FINAL_ZH1.csv` / `FINAL_ZH5.csv`, а не из `DM_TEKUSHCHIE.csv` (толкования (59), (65), (66)).
"""

from __future__ import annotations

import json
import re

from . import src

DM_FILE = f"{src.OT}/STAT/FINAL_ZH1.csv"  # девять основных DM (Ж1), Холм m = 9
OOS_FILE = f"{src.OT}/STAT/R11_ZNACH.csv"  # окно 2022–2025 рядом с full
HYP_FILE =f"{src.OT}/STAT/FINAL_ZH5.csv"  # проверка всех гипотез (Ж5)
OTL_FILE = f"{src.OT}/PROTOKOL_OTLOZH.md"
V4B_FILE = f"{src.OT}/VERIFY_R4B.md"
CONFIRMED = "подтверждена по принятому критерию"
PARTIAL = "подтверждена частично"


def hybrid_block(root, h: int) -> dict:
    """Блок `hybrid` манифеста FIX_h<h>.json (выпуск R8): канал, ступень, числа и статус проверки — единственное определение канала гибрида; манифест — вход снимка `src.CLOSED` (sha)."""
    b = json.loads(src.text(root, f"{src.OT}/FIX/FIX_h{h}.json")).get("hybrid")
    if not b or "numbers" not in b or "stage" not in b:
        raise SystemExit(f"ОТКАЗ: FIX_h{h}.json: нет блока hybrid с каналом гибрида (выпуск R8)")
    return b


def hybrid_channel(root, h: int) -> tuple:
    """(М17 full гибрида шкалы О, принято ступеней, 'резерв = <модель>' или '') по блоку `hybrid` манифеста FIX: у R8 на всех h принята одна ступень (пул), резерва нет."""
    b = hybrid_block(root, h)
    return float(b["numbers"]["m17_full"]), 1, ""


hybrid_c4 = hybrid_channel  # прежнее имя (итог цикла 4 из C4_FULL.md): его зовёт `cells.py`; значение — из манифеста


def hybrid_verified(root, h: int) -> bool:
    """Независимая проверка канала гибрида: статус блока `hybrid` манифеста — «воспроизведено» или «с замечаниями» (реестр вердиктов и отчёт проверяющего, `fix_h_hyb.verify`)."""
    return hybrid_block(root, h)["verify"]["status"] in ("воспроизведено", "с замечаниями")


def dm_main(root) -> list:
    """Девять основных сравнений (family main, window full) из FINAL_ZH1.csv; не девять — отказ."""
    rs = [dict(r) for r in src.rows(root, DM_FILE) if r["family"] == "main" and r["window"] == "full"]
    if len(rs) != 9:
        raise SystemExit(f"ОТКАЗ: {DM_FILE}: основных сравнений full {len(rs)}, нужно 9")
    if (root / OOS_FILE).is_file():  # окно 2022–2025 рядом с full (Ж-324 п. 8): статус и p Холма окна — из R11_ZNACH.csv, те же девять сравнений
        oos = {(r["h"], r["Гипотеза"]): r for r in src.rows(root, OOS_FILE) if r["Окно"] == "full" and r["Семейство"].startswith("точная")}
        for r in rs:
            o = oos.get((r["h"], r["hyp"]))
            if o is None:
                raise SystemExit(f"ОТКАЗ: {OOS_FILE}: нет окна 2022–2025 для {r['hyp']} h={r['h']}")
            r["status_oos"], r["p_holm_oos"] = o["Статус, 2022–2025"], o["p Холма, 2022–2025"].replace(",", ".")  # в R11 десятичная запятая
    return rs


def dm_text(rs: list, model: str, h: int) -> tuple:
    """(текст «гибрид против <модель>», подтверждено 1/0) по строке FINAL_ZH1.csv; у резерва — «справочно»."""
    sel = [r for r in rs if int(r["h"]) == h and r["base"].startswith(model + ":")]
    if len(sel) != 1:
        raise SystemExit(f"ОТКАЗ: {DM_FILE}: для {model} h={h} строк {len(sel)}, нужна одна")
    r = sel[0]
    p = lambda x: f"{float(x):.3f}".replace(".", ",")
    ref = f" (резерв; справочно p Холма {p(r['p_holm'])})" if r["reserve"] == "да" else f" (p Холма {p(r['p_holm'])}; p бутстрапа {p(r['p_boot'])})"
    win = f"; окно 2022–2025: {r['status_oos']} (p Холма окна {p(r['p_holm_oos'])})" if "status_oos" in r else ""
    return f"гибрид против {model}: {r['status']}{ref}{win}", int(r["status"] == CONFIRMED)


def oos_confirmed(rs: list) -> int:
    """Основные сравнения, подтверждённые на full И на окне 2022–2025 (Ж-324 п. 8): статус окна — тем же критерием (45)."""
    return sum(r["status"] == CONFIRMED and r.get("status_oos", "").startswith(CONFIRMED) for r in rs)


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



def deferred_done(root) -> bool:
    """Отложенная проверка исполнена? Протокол v2 называет себя «документ, не исполнение» — пока эта фраза в нём, нет."""
    return "документ, не исполнение" not in src.text(root, OTL_FILE)
