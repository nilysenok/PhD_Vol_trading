"""Входы по горизонтам (импорт готовых панелей действующих версий) и опора: h22 — `lgbm_h22n.panel`, h5 — `lgbm_h5c.inputs` (панель dev, фильтр даты при чтении), h1 — `lgbm_h1a`.

Каждая функция возвращает (мир, ln f по строкам пар, sha входов для ключа). Только dev (≤ 31.12.2021).
"""
from __future__ import annotations

import hashlib

from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h5c import inputs as h5in, spec as h5spec
from models_v2.gl3v.lgbm_nhtik import opora


def world22(root) -> tuple:
    """((pr, X, y), H, dsha): пары h22 шкалы О, 234 входа, цель ln(RV + 1e-10); H — ln f опоры."""
    pr, X, y, _cols = panel.build_matrix(root)
    return (pr, X, y), opora.init_vector(pr, 22), panel.data_sha(root)


def world5(root) -> tuple:
    """(мир h5c (pr, X15, y …), H, dsha): пары h5 шкалы О, 15 входов GF175."""
    paths = h5spec.mk_paths(root)
    w = h5in.world(paths)
    return w, opora.init_vector(w.pr, 5), h5in.sha_files(paths)


def sha_of(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()
