"""Рисование рисунков главы 3 по FigData. Оформление — как в старых скриптах диссертации; числа данных сюда приходят только из FigData.

Литералы здесь — оформление (размеры, цвета, прозрачность); тест-сканер `tests/test_gl3v_fig_literals.py` запрещает в этом файле
числа с тремя и более десятичными знаками и списки из четырёх и более чисел.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from . import spec  # noqa: E402
from .data import FigData  # noqa: E402

PAIR = {"HAR-J": "#1f4e79", "GJR-GARCH": "#8b1a1a"}
MULTI = {"HAR-J": "#999999", "XGBoost": "#2166AC", "LightGBM": "#67A9CF", "Гибрид": "#1B9E37", "LSTM": "#D6604D",
         "GRU": "#F4A582", "GJR-GARCH": "#8b1a1a"}
CAT = {"Гибридная": "#1B9E37", "Бустинг": "#2166AC", "RNN": "#D6604D", "Классическая": "#999999"}
LINE = {"HAR-J": ("--", "s", 1.8, 5, 2), "XGBoost": ("-", "o", 1.8, 5, 3), "LightGBM": ("-", "^", 1.8, 5, 3),
        "Гибрид": ("-", "D", 2.8, 6, 4)}
YLAB = "QLIKE (М17)"


def setup() -> None:
    names = {f.name for f in fm.fontManager.ttflist}
    serif = ["Times New Roman"] if "Times New Roman" in names else []
    plt.rcParams.update({"font.family": "serif", "font.serif": serif + ["DejaVu Serif"], "font.size": 12,
                         "axes.unicode_minus": False})


def _colors(d: FigData) -> dict:
    if d.fig.categories:
        return CAT
    return PAIR if d.fig.models == spec.PAIR_MODELS else MULTI


def _series(d: FigData) -> list:
    return list(dict.fromkeys(r["series"] for r in d.rows))


def _val(d: FigData, s: str, x) -> float:
    return next(r["M17"] for r in d.rows if r["series"] == s and r["x"] == x)


def _top(v: float) -> float:
    return math.ceil(v * 1.15 * 20) / 20  # верх оси — ближайшее кратное 0,05 над максимумом с запасом 15 %


def _foot(d: FigData) -> str:
    where = spec.WINDOW_LABEL if d.fig.kind != "lines" else f"по годам {spec.YEARS[0]}–{spec.YEARS[-1]}"
    first = f"QLIKE — М17 (среднее по 17 бумагам), {where}; D1 — отдельным столбцом в {d.fig.stem}.csv"
    return "\n".join([first] + d.notes)


def _bar(d: FigData):
    s = _series(d)
    vals = [_val(d, m, d.fig.h) for m in s]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    bars = ax.bar(s, vals, color=[_colors(d)[m] for m in s], width=0.5, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel(YLAB)
    ax.set_title(d.fig.title, fontsize=13, fontweight="bold", pad=10)
    ax.set_ylim(0, _top(max(vals)))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--", color="gray")
    ax.tick_params(axis="x", length=0)
    return fig


def _bar3d(d: FigData):
    s = _series(d)
    fig = plt.figure(figsize=(10, 7.5), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    w = 0.45
    for i in range(len(s) - 1, -1, -1):  # от дальнего ряда к ближнему — правильное перекрытие
        for j in range(len(spec.HS) - 1, -1, -1):
            ax.bar3d(j - w / 2, i - w / 2, 0, w, w, _val(d, s[i], spec.HS[j]), color=_colors(d)[s[i]], alpha=0.9,
                     edgecolor="black", linewidth=0.3, shade=True)
    ax.set_xticks(range(len(spec.HS)), [f"H={h}" for h in spec.HS], fontsize=11)
    ax.set_yticks(range(len(s)), s, fontsize=9)
    ax.set_xlabel("Горизонт прогнозирования", labelpad=10)
    ax.set_ylabel("Категория модели" if d.fig.categories else "Модель", labelpad=15)
    ax.set_zlabel(YLAB, labelpad=10)
    ax.set_zlim(0, _top(max(r["M17"] for r in d.rows)))
    ax.view_init(elev=25, azim=-50)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.fill = False
        a.pane.set_edgecolor("lightgrey")
    fig.suptitle(d.fig.title, fontsize=14, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.0, right=0.85)  # подпись оси Z 3D-графика иначе обрезается справа
    return fig


def _lines(d: FigData):
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="white")
    for m in _series(d):
        pts = [(r["x"], r["M17"]) for r in d.rows if r["series"] == m]
        ls, mk, lw, ms, z = LINE[m]
        ax.plot(*zip(*pts), label=m, color=MULTI[m], linestyle=ls, marker=mk, linewidth=lw, markersize=ms, zorder=z)
    ax.set_xlabel("Год")
    ax.set_ylabel(YLAB)
    ax.set_title(d.fig.title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(spec.YEARS, [str(y) for y in spec.YEARS], fontsize=10)
    ax.legend(fontsize=10, loc="upper left", framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    return fig


def draw_kal(rows: list, path: Path, tag: str) -> None:
    """Столбцы «без калибровки» / «с калибровкой» и линия цели по моделям и горизонтам; данные — строки `kalfig.rows`."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    setup()
    models = list(dict.fromkeys(r["model"] for r in rows))
    fig, axes = plt.subplots(1, len(spec.HS), figsize=(16, 5.5), facecolor="white")
    for ax, h in zip(axes, spec.HS):
        by = {r["model"]: r for r in rows if r["h"] == h}
        for i, m in enumerate(models):
            r = by[m]
            if r["M17_without"] is None:
                ax.text(i, 0, "нет full", rotation=90, va="bottom", ha="center", fontsize=9)
                continue
            ax.bar(i - 0.2, r["M17_without"], 0.38, color="#999999", edgecolor="black", linewidth=0.5)
            ax.bar(i + 0.2, r["M17_with"], 0.38, color="#2166AC", edgecolor="black", linewidth=0.5)
            if r["target"] is not None:
                ax.hlines(r["target"], i - 0.45, i + 0.45, colors="#D6604D", linewidth=2.5, zorder=5)
        ax.set_xticks(range(len(models)), models, rotation=45, ha="right", fontsize=10)
        ax.set_title(f"H={h}", fontsize=13, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3, linestyle="--", color="gray")
    axes[0].set_ylabel(YLAB + ", full 2017–2025")
    fig.legend(handles=[Patch(color="#999999", label="без калибровки"), Patch(color="#2166AC", label="с калибровкой (основная по (30))"),
                        Line2D([], [], color="#D6604D", linewidth=2.5, label="цель (М17, (32))")], fontsize=10, loc="upper center",
               bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False)
    fig.suptitle("QLIKE (М17): без калибровки, с калибровкой и цель", fontsize=14, fontweight="bold", y=1.03)
    fig.text(0.5, -0.16,"У моделей без цели линии нет (GJR-GARCH, LSTM, GRU); гибрид — только dev, full нет; данные — fig_kal.csv", ha="center", va="top",
             fontsize=8, fontstyle="italic", color="#666666")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.2, metadata={"Software": None, "Description": tag})
    plt.close(fig)


def draw(d: FigData, path: Path, tag: str) -> None:
    """Рисунок в PNG; в метаданные пишется `tag` (sha256 CSV данных) — по нему `--check` видит устаревший PNG."""
    setup()
    fig = {"bar": _bar, "bar3d": _bar3d, "lines": _lines}[d.fig.kind](d)
    fig.text(0.5, 0.0, _foot(d), ha="center", va="top", fontsize=8, fontstyle="italic", color="#666666")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.2,
                metadata={"Software": None, "Description": tag})
    plt.close(fig)
