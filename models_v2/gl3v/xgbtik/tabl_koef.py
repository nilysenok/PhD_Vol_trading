"""Коэффициенты опоры (линейная HAR своей бумаги): среднее и разброс по бумагам для якоря и горизонта; источник — `har_final` меты ячеек
(МНК на обучающих строках итоговой модели якоря), разброс — стандартное отклонение по бумагам с ddof = 1 (одно определение на проект, Д7).
"""
from __future__ import annotations

import statistics


def check_len(stage: str, regs: list, cells: dict) -> None:
    """Число коэффициентов `har_final` = константа + число регрессоров (None — опора не оценена, пропускается)."""
    for (h, y), row in cells.items():
        for t, m in row.items():
            har = m["har_final"]
            if har is not None and len(har) != len(regs) + 1:
                raise ValueError(f"{stage} {t} h{h} {y}: коэффициентов {len(har)}, регрессоров {len(regs)} + константа")


def rows(regs: list, cells: dict, horizons, years) -> list:
    """По (h, якорь, коэффициент): бумаг, среднее, sd (ddof = 1; одна бумага — пусто), мин, макс; ряд `n_train` — среднее строк обучения."""
    labels = ["const"] + [r[0] for r in regs]
    out = []
    for h in horizons:
        for y in years:
            row = cells[(h, y)]
            har = [m["har_final"] for m in row.values() if m["har_final"] is not None]
            for i, lab in enumerate(labels):
                xs = [c[i] for c in har]
                out.append({"h": h, "year": y, "coef": lab, "n": len(xs), "mean": statistics.fmean(xs) if xs else None,
                            "sd": statistics.stdev(xs) if len(xs) > 1 else None, "min": min(xs, default=None), "max": max(xs, default=None)})
            tr = [m["n_train_final"] for m in row.values()]
            out.append({"h": h, "year": y, "coef": "n_train", "n": len(tr), "mean": statistics.fmean(tr),
                        "sd": statistics.stdev(tr) if len(tr) > 1 else None, "min": min(tr), "max": max(tr)})
    return out
