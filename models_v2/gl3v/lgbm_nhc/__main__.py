"""`python3 -m models_v2.gl3v.lgbm_nhc [--check]` — сборка BYLO.csv / BYLO.md; `--check` — сверка с воротами и запиской HAR-J (до 6 знаков)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from . import bylo

OUT = Path(__file__).resolve().parents[3] / "docs/plany/lgbm/nh/chtenie"
ORDER = ["H1-5.OBA", "H5-7.SREZ", "H22-11.ENS.K", "H22-18.ENSK1.K", "H22-60.BAG", "H22-60.BAGK1", "HAR-J K14.W62"]
LABEL = {"HAR-J K14.W62": "HAR-J нов."}


def get(t: pd.DataFrame, v: str, h: int, w: str, r: str = "A", col: str = "m17"):
    s = t[(t.version == v) & (t.h == h) & (t.window == w) & (t.reading == r)]
    return s[col].iloc[0] if len(s) else float("nan")


def check(t: pd.DataFrame) -> int:
    bad = 0
    for (v, w, r), x in bylo.GATES.items():
        got = get(t, v, {"H1": 1, "H5": 5, "H2": 22}[v[:2]], w, r)
        ok = abs(got - x) < 5e-7
        bad += not ok
        print(f"{'ок ' if ok else 'НЕТ'} ворота {v} {w} {r}: {got:.6f} / {x:.6f}")
    for (h, w, r), x in bylo.HARJ_KNOWN.items():
        got = get(t, "HAR-J K14.W62", h, w if w == "full" else "t2019_otd", r)
        ok = abs(got - x) < 5e-7
        bad += not ok
        print(f"{'ок ' if ok else 'НЕТ'} HAR-J h{h} {w} {r}: {got:.6f} / {x:.6f}")
    return bad


def fmt(x) -> str:
    return "—" if pd.isna(x) else f"{x:.6f}".replace(".", ",")


def md(t: pd.DataFrame) -> str:
    """Таблицы шириной не больше 60 знаков."""
    out = ["# «Было»: М17 в двух чтениях", "", "Из сохранённых рядов, обучений нет.",
           "А — строка относится к году даты прогноза;", "Б — плюс цель не позже конца окна.", ""]
    for w, title in (("full", "full 2017–2025 (Б: цель ≤ 31.12.25)"), ("dev", "dev 2017–2021 (Б: цель ≤ 31.12.21)")):
        out += [f"## {title}", "", "| версия | h | А | Б | строк А | снято |", "|---|---|---|---|---|---|"]
        for v in ORDER:
            for h in sorted(t[t.version == v].h.unique()):
                na, nb = get(t, v, h, w, "A", "n"), get(t, v, h, w, "B", "n")
                out.append(f"| {LABEL.get(v, v)} | {h} | {fmt(get(t, v, h, w))} | {fmt(get(t, v, h, w, 'B'))} | {int(na)} | {int(na - nb)} |")
        out.append("")
    out += ["## Тест 2019 (чтения равны)", "", "| версия | h | из full | отд. прогон |", "|---|---|---|---|"]
    for v in ORDER:
        for h in sorted(t[t.version == v].h.unique()):
            out.append(f"| {LABEL.get(v, v)} | {h} | {fmt(get(t, v, h, 't2019_iz_full'))} | {fmt(get(t, v, h, 't2019_otd'))} |")
    out += ["", "h1 без дообучения на 2018 г. (вариант б):", fmt(get(t, "H1-5.OBA", 1, "t2019_otd_b")) + ".",
            "«Отд. прогон» — записанные числа", "(`ITOG_2019.csv`), не пересчёт; у `H22-60.*` нет."]
    return "\n".join(out) + "\n"


def main(argv: list) -> int:
    t = bylo.build()
    if "--check" in argv:
        return 1 if check(t) else 0
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "BYLO.csv", index=False, float_format="%.9f")
    text = md(t)
    (OUT / "BYLO.md").write_text(text, encoding="utf-8")
    print(f"BYLO.csv: {len(t)} строк; ширина BYLO.md ≤ {max(len(s) for s in text.splitlines())}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
