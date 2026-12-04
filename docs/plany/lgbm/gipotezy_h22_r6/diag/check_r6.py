"""Проверки гейтов листа В11-H22R6: `python3 docs/plany/lgbm/gipotezy_h22_r6/diag/check_r6.py cards | nofull | expect | conc | order | report` (из корня копии).
Ничего не пишет; код возврата 0 — проверка прошла."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
FIELDS = ("## Механизм", "## Что меняется в коде", "## Ожидаемый эффект на dev", "## Отличие от ближайшей непрошедшей ступени", "## Критерий успеха (до счёта)",
          "## Критерий остановки", "## Число обучений", "## Проверки утечек", "## Пометка о full")
BAN = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH", "VOROTA_REZULTAT", "itog/", "srav/", "t19/", "ZHURNAL", "H22KF", "H22M/", "div", "K1", "h22k", ".env")
ROWMAP = {"H22-34": "H22-34а"}


def cards() -> tuple:
    cs = sorted(DOC.glob("H22-3[2-9].md"))
    bad = [c.name for c in cs if not all(f in c.read_text(encoding="utf-8") for f in FIELDS) or "Статус:" not in c.read_text(encoding="utf-8")]
    ok = len(cs) >= 4 and not bad
    return ok, f"cards: N = {len(cs)} {'≥ 4, поля OK' if ok else 'ОШИБКА ' + ' '.join(bad)} ({' '.join(c.stem for c in cs)})"


def nofull() -> tuple:
    rf = pd.read_csv(HERE / "READ_FILES_R6.csv")
    hit = [f for f in rf["file"] if any(b in f for b in BAN)]
    meta = pd.read_csv(HERE / "Q0_meta.csv").iloc[0]
    tp_ok = pd.Timestamp(meta["max_tp"]) <= pd.Timestamp("2021-12-31")
    cols = [c for p in HERE.glob("*.csv") for c in pd.read_csv(p, nrows=0).columns if re.search(r"20(2[2-9])", str(c))]
    ok = not hit and tp_ok and not cols
    return ok, f"nofull: {'OK' if ok else 'ОШИБКА'} (входов {len(rf)}, запрещённых {len(hit)}, max t⁺ {meta['max_tp']}, столбцов лет ≥ 2022: {len(cols)})"


def expect() -> tuple:
    G = pd.read_csv(HERE / "G1_gipotezy.csv").set_index("ряд")
    out, ok = [], True
    for c in sorted(DOC.glob("H22-3[2-9].md")):
        m = re.search(r"Ожидание \(G1\): к_ENSK_% = (-?[0-9.]+)", c.read_text(encoding="utf-8"))
        rid = ROWMAP.get(c.stem, c.stem)
        if not m or rid not in G.index:
            ok = False
            out.append(f"{c.stem}: нет строки ожидания или ряда")
            continue
        v, t = float(m.group(1)), float(G.loc[rid, "к_ENSK_%"])
        good = abs(v - t) <= 0.01
        ok &= good
        out.append(f"{c.stem} {v:+.3f} ~ {t:+.3f} {'ok' if good else 'РАСХОЖДЕНИЕ'}")
    return ok, f"expect: {'OK' if ok else 'ОШИБКА'} ({'; '.join(out)})"


def conc() -> tuple:
    C1 = pd.read_csv(HERE / "C1_konc.csv").set_index("ряд")
    a = C1.loc["ENS.K, все строки"]
    meta = pd.read_csv(HERE / "Q0_meta.csv").iloc[0]
    four = all(f"top_{t}%" in C1.columns for t in ("0.5", "1", "2", "5"))
    s_ok = abs(float(a["М17_сумма"]) - float(meta["M17_пересчёт"])) < 1e-9
    C2 = pd.read_csv(HERE / "C2_sostav.csv")
    c2_ok = "1% худших" in C2.columns and len(C2) > 30
    ok = four and s_ok and c2_ok
    return ok, (f"conc: {'OK' if ok else 'ОШИБКА'} (0,5 / 1 / 2 / 5 %: {a['top_0.5%']:.4f} / {a['top_1%']:.4f} / {a['top_2%']:.4f} / {a['top_5%']:.4f}; "
                f"сумма вкладов {a['М17_сумма']:.6f} = М17 {meta['M17_пересчёт']:.6f}; признаков состава {len(C2)})")


def order() -> tuple:
    plan = (HERE / "PLAN_R6.md").stat().st_mtime
    gs = sorted(HERE.glob("G*.csv"))
    ok = bool(gs) and all(plan < g.stat().st_mtime for g in gs)
    return ok, f"order: {'OK' if ok else 'ОШИБКА'} (PLAN_R6.md старше {len(gs)} таблиц гипотез)"


def report() -> tuple:
    p = DOC / "OTCHET_V11_H22R6.md"
    if not p.exists():
        return False, "report: нет файла"
    t = p.read_text(encoding="utf-8")
    need = ("Своя ошибка", "Кривая концентрации", "Таблица гипотез", "Честная оценка", "Просмотрено строк", "Гейты", "Требует решения", "Первые три", "Отступления")
    miss = [n for n in need if n not in t]
    return not miss, f"report: {'OK' if not miss else 'нет разделов: ' + ', '.join(miss)}"


def main(argv: list) -> int:
    fn = {"cards": cards, "nofull": nofull, "expect": expect, "conc": conc, "order": order, "report": report}
    if len(argv) != 1 or argv[0] not in fn:
        print("использование: check_r6.py " + " | ".join(fn))
        return 2
    ok, msg = fn[argv[0]]()
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
