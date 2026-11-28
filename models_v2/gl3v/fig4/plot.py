"""Рисование: три панели — первоначальная, воспроизведённая, итоговая версии; числа приходят только из строк CSV (Agg, без GUI)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANELS = (("первоначальная", "Первоначальная (скрипт диссертации)"), ("воспроизведённая", "Воспроизведённая (сохранённые прогнозы)"),
          ("итоговая", "Итоговая (снимок TAB3)"))
COLORS = {"HAR-J": "#999999", "XGBoost": "#2166AC", "LightGBM": "#67A9CF", "Гибрид": "#1B9E37", "GJR-GARCH": "#8b1a1a",
          "LSTM": "#D6604D", "GRU": "#F4A582", "Гибридная": "#1B9E37", "Бустинг": "#2166AC", "RNN": "#D6604D", "Классическая": "#999999"}
MARK = {"HAR-J": "s", "XGBoost": "o", "LightGBM": "^", "Гибрид": "D"}


def _series(rows: list) -> list:
    return list(dict.fromkeys(r["ряд"] for r in rows))


def _pts(rows: list, s: str, col: str) -> list:
    return [(r["x"], r[col]) for r in rows if r["ряд"] == s and r[col] is not None]


def _bars(ax, rows: list, col: str) -> None:
    names = _series(rows)
    xs = sorted({r["x"] for r in rows})
    w = 0.8 / max(len(names), 1)
    for i, s in enumerate(names):
        for x, v in _pts(rows, s, col):
            ax.bar(xs.index(x) + (i - (len(names) - 1) / 2) * w, v, w * 0.9, color=COLORS.get(s), label=s)
    ax.set_xticks(range(len(xs)), [f"H={x}" for x in xs])


def _lines(ax, rows: list, col: str) -> None:
    for s in _series(rows):
        p = _pts(rows, s, col)
        if p:
            ax.plot([a for a, _ in p], [b for _, b in p], marker=MARK.get(s, "o"), color=COLORS.get(s), label=s)


def _panel(ax, rows: list, col: str, title: str, lines: bool) -> None:
    ax.set_title(title, fontsize=9)
    (_lines if lines else _bars)(ax, rows, col)
    if not any(r[col] is not None for r in rows):
        ax.text(0.5, 0.5, "нет ряда", ha="center", transform=ax.transAxes)
    ax.grid(alpha=0.3)
    h, lab = ax.get_legend_handles_labels()
    keep = dict(zip(lab, h))
    if keep:
        ax.legend(keep.values(), keep.keys(), fontsize=7)


def draw(fig, rows: list, path: Path, tag: str) -> None:
    """PNG детерминирован: без даты и версии в метаданных; в поле Description — sha256 CSV, из которого нарисован."""
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "axes.unicode_minus": False})
    f, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (col, title) in zip(axes, PANELS):
        _panel(ax, rows, col, title, fig.kind == "year")
    axes[0].set_ylabel("QLIKE (М17)")
    f.suptitle(f"Рисунок {fig.num}. {fig.title}", fontsize=11)
    notes = sorted({r["статус"] for r in rows if r["статус"] != "ок"})
    ver = sorted({r["версия"] for r in rows if r["ряд"] == "Гибрид" and r["версия"]})
    foot = f"{fig.period}. Агрегация: {fig.agg}."
    foot += " Гибрид: " + "; ".join(ver) + "." if ver else ""
    foot += " " + "; ".join(notes) if notes else ""
    f.tight_layout()
    f.subplots_adjust(bottom=0.2, top=0.86)
    f.text(0.01, 0.01, foot, fontsize=6.5, va="bottom", wrap=True)
    f.savefig(path, dpi=110, metadata={"Software": None, "Description": tag})
    plt.close(f)
