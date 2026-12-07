"""HARJ-PRIL, `P_b_bumagi.md`: QLIKE по 17 бумагам, три горизонта, два периода (2017–2025 и 2017 — 03.02.2026). Источник — `ITOG2/PERIOD_BUMAGI.csv` (QLIKE бумаги по строкам периода; строка «М17» — среднее по 17 бумагам)."""
from __future__ import annotations

from . import pr_fmt as F, pr_src as R

FILE = "P_b_bumagi.md"
HEAD = ["бумага", "2017–2025", "до 03.02.26", "разн., %"]


def rows_h(b, h: int) -> list:
    s = b[b["h"] == h].set_index("бумага")
    return [[t, F.num(s.loc[t, "до_2025"]), F.num(s.loc[t, "до_03.02.2026"]), F.pct((s.loc[t, "до_03.02.2026"] / s.loc[t, "до_2025"] - 1) * 100, 2)] for t in list(s.index)]


def concl(b, h: int) -> str:
    s = b[(b["h"] == h) & (b["бумага"] != "М17")].set_index("бумага")["до_2025"]
    lo, hi = s.idxmin(), s.idxmax()
    m = b[(b["h"] == h) & (b["бумага"] == "М17")].iloc[0]
    return (f"На h{h} наименьший QLIKE за 2017–2025 у {lo} ({F.num(s[lo])}), наибольший у {hi} ({F.num(s[hi])}); М17 — {F.num(m['до_2025'])} против {F.num(m['до_03.02.2026'])} до 03.02.2026.")


def build() -> str:
    d = F.Doc("б", "Приложение (б): QLIKE по 17 бумагам", [R.STATUS, "Источник: `docs/plany/harj/ITOG2/PERIOD_BUMAGI.csv` (таблица «QLIKE по 17 бумагам» пакета новой базовой, раздел 2 `ITOG2/ITOG.md`). QLIKE бумаги — среднее по строкам периода; «М17» — среднее по 17 бумагам; «разн.» — период до 03.02.2026 к периоду 2017–2025, %.", R.BUILD])
    b = R.csv("ITOG2/PERIOD_BUMAGI.csv")
    for h in R.H:
        d.table(f"QLIKE по бумагам, горизонт h{h}, два периода", HEAD, rows_h(b, h), concl(b, h))
    return d.text()
