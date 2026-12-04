"""Форма прогноза версии: доля c и определение s² — из кода форм (`tabl_forma_probe`, отдельный процесс), а не из текста генератора."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from functools import lru_cache

from .consts import ROOT
from .tabl_cfg import ERR_TAIL

PROBE = "models_v2.gl3v.xgbtik.tabl_forma_probe"
S2_TEXT = {"s2_tr": "дисперсия остатков ln RV − ŷ на обучающей части итоговой модели якоря (в выборке)",
           "s2_val": "дисперсия остатков ln RV − ŷ на валидационном году Y−1 модели, обученной без него (вне выборки)",
           "s2_v": "дисперсия вневыборочных остатков по валидационным годам всех якорей до Y включительно (своя бумага)"}


@lru_cache(maxsize=1)
def probe() -> dict:
    """{форма: (c, столбец s² | None)}; ошибка процесса — RuntimeError с его выводом."""
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-m", PROBE], cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"зонд форм: код {r.returncode}\n{r.stderr[-ERR_TAIL:]}")
    return {k: (v[0], v[1]) for k, v in json.loads(r.stdout.strip().splitlines()[-1]).items()}


def describe(form: str, table: dict | None = None) -> dict:
    """{c, s2_col, formula, s2_text} формы; неизвестная форма — ValueError."""
    table = probe() if table is None else table
    if form not in table:
        raise ValueError(f"форма {form} неизвестна коду (известны: {', '.join(table)})")
    c, col = table[form]
    if col is None:
        return {"c": c, "s2_col": None, "formula": "exp(ŷ)", "s2_text": "поправки нет"}
    return {"c": c, "s2_col": col, "formula": f"exp(ŷ + {c:g}·s²)", "s2_text": f"s² — {S2_TEXT[col]}"}
