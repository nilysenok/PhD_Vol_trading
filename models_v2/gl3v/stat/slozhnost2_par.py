"""Р5-SLOZH: граница Парето «точность — сложность» по паре (М17 dev, параметры); меньше — лучше по обеим осям (толкование (43), (88))."""
from __future__ import annotations

from pathlib import Path


CONTROL_NOTE = "контроль HAR-RV: вне границы (101)"


def has_point(r: dict) -> bool:
    if str(r.get("status", "")).startswith("контроль"):  # HAR-RV без скачков — не версия HAR-J: в границу и на рисунок не входит (Р5-FIXR6)
        return False
    x, y = r.get("m17_dev"), r.get("params")
    return isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(y, bool) and x == x and y == y


def dominated(r: dict, pool: list) -> bool:
    """Точка `r` доминируется, если в `pool` есть точка не хуже по обеим осям и строго лучше хотя бы по одной."""
    x, y = r["m17_dev"], r["params"]
    return any(o["m17_dev"] <= x and o["params"] <= y and (o["m17_dev"] < x or o["params"] < y) for o in pool)


def front(rows: list) -> list:
    pts = [r for r in rows if has_point(r)]
    return [r for r in pts if not dominated(r, pts)]


def mark(rows: list) -> None:
    """`pareto_model` — граница внутри (модель, h); `pareto_all` — граница внутри h по всем моделям. Нет числа параметров — текст причины."""
    for key, col in ((("h", "model"), "pareto_model"), (("h",), "pareto_all")):
        for r in rows:
            if str(r.get("status", "")).startswith("контроль"):
                r[col] = CONTROL_NOTE
                continue
            if not has_point(r):
                r[col] = "нет числа параметров" if r.get("m17_dev") is not None else "нет М17 dev"
                continue
            pool = [o for o in rows if has_point(o) and all(o[k] == r[k] for k in key)]
            r[col] = "нет" if dominated(r, pool) else "да"


def plot(rows: list, h: int, path: Path) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    pts = [r for r in rows if r["h"] == h and has_point(r)]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    models = sorted({r["model"] for r in pts})
    for i, m in enumerate(models):
        for wait in (False, True):
            sel = [r for r in pts if r["model"] == m and r["status"].startswith("ждёт") == wait]
            ax.scatter([r["params"] for r in sel], [r["m17_dev"] for r in sel], s=55, marker="D" if wait else "o", color=f"C{i}",
                       facecolors="none" if wait else f"C{i}", label=m + (" (S2, ждёт проверки)" if wait else "") if sel else None)
    fr = sorted(front(pts), key=lambda r: (r["params"], r["m17_dev"]))
    ax.step([r["params"] for r in fr], [r["m17_dev"] for r in fr], where="post", color="k", lw=1, ls="--", label="общая граница")
    for r in pts:
        ax.annotate(r["version"], (r["params"], r["m17_dev"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("параметры (линейные: коэффициенты; деревья: листья; сети: веса; GJR: нижняя оценка), лог. шкала")
    ax.set_ylabel("QLIKE (М17 dev), меньше — лучше")
    ax.set_title(f"Граница Парето «точность — сложность», h = {h}", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
