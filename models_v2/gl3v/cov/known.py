"""Известные ответы главной таблицы (`--check-known`); мутанты — в tests/test_gl3v_cov_*.py."""

from __future__ import annotations

from . import cells as C
from . import src


def run() -> int:
    bad = []
    if abs(C.s_pct(0.48, 0.3742) - 22.0416) > 1e-3:  # блок п. 4.2: HAR-J h=1 — 22,1 %
        bad.append("S: 100·(0,48 − 0,3742)/0,48 ≠ 22,04")
    if C.s_pct(0.9, 0.9137) >= 0:
        bad.append("S: цель не достигнута — S должна быть отрицательной")
    cs = C.build()
    if [(c.model, c.h) for c in cs] != [(m, h) for h in src.HS for m in src.MODELS[:3]] + [("Гибрид", h) for h in src.HS]:
        bad.append("12 ячеек: порядок или число")
    if any(c.achieved for c in cs if c.model == "Гибрид" and c.status.endswith("резерв")):
        bad.append("гибрид-резерв засчитан как достижение (толкование (47))")
    cn = C.counters(cs)
    if cn["достигнуто"][0] != sum(c.achieved for c in cs):
        bad.append("счётчик 1 ≠ числу достигнутых ячеек")
    print("; ".join(bad) if bad else f"известный ответ ок: S, 12 ячеек, резерв гибрида не достижение, счётчик 1 = {cn['достигнуто'][0]}")
    return 1 if bad else 0
