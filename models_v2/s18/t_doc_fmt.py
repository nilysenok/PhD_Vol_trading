"""S-T-DOC: форматирование и чтение входов отчёта `S_TL_REPORT.md` (`t_doc`). Только чтение; ни одного вписанного числа результата.
Публичное API: `REP`, `CKPT`, `OUTS`, `load(rep)`, `table(head, rows)`, `f6`, `c6`, `v6`, `g`, `pv`, `pct`, `cap`, `tm`, `pick`, `first_comment(rep)`."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.s18.z_doc_fmt import cap, pick, pv, tm  # noqa: F401  (реэкспорт)

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "docs/otchety/harj_struct"
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
KEYS = ("table", "stats", "guard", "conc", "years", "spa", "mcs", "power", "params", "sel", "dec")
OUTS = {k: "S_TL_%s.csv" % k.upper() for k in KEYS}


def load(rep: Path = REP) -> dict:
    """Таблицы `S_TL_*.csv` (комментарии `#` отброшены) и `S_T_C0.csv` под ключом «c0»."""
    t = {k: pd.read_csv(rep / n, comment="#") for k, n in OUTS.items()}
    t["c0"] = pd.read_csv(rep / "S_T_C0.csv")
    return t


def first_comment(rep: Path = REP) -> str:
    """Первая строка-комментарий `S_TL_TABLE.csv` без «# » — пометка разд. 9.6, как её записал T-EVAL."""
    return (rep / OUTS["table"]).read_text(encoding="utf-8").splitlines()[0].lstrip("# ")


def table(head: list, rows: list) -> str:
    esc = lambda c: str(c).replace("|", "/")          # «|» внутри ячейки ломает таблицу markdown
    out = ["| " + " | ".join(esc(h) for h in head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows])


def f6(x) -> str:
    return "—" if pd.isna(x) else "%+.6f" % x


def c6(d, lo, hi) -> str:
    return "—" if pd.isna(d) else f6(d) if pd.isna(lo) else "%+.6f [%+.6f; %+.6f]" % (d, lo, hi)


def v6(x) -> str:
    """Число (в том числе строкой из смешанной колонки) — «%+.6f», иное — как есть."""
    try:
        return "%+.6f" % float(x)
    except (TypeError, ValueError):
        return "—" if pd.isna(x) else str(x)


def g(x) -> str:
    if pd.isna(x):
        return "—"
    try:
        return "%.6g" % float(x)
    except (TypeError, ValueError):
        return "—" if pd.isna(x) else str(x)


def pct(x) -> str:
    """Доля → проценты (владельцу — проценты)."""
    return "—" if pd.isna(x) else "%.3f %%" % (100 * float(x))
