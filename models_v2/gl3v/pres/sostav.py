"""Состав 17 бумаг для слайдов 6 и 24: списки блока п. 6, архивный состав из кода gl3v, название и сектор из SOSTAV_17.md."""
from __future__ import annotations

import ast
import re

from .src import BLOCK, DATA_PY, SOSTAV, BuildError, Src


def block_list(src: Src, sect: str) -> list[str]:
    """Первая непустая строка после заголовка «## <sect>» блока — список тикеров через запятую."""
    lines = src.lines(BLOCK)
    for i, ln in enumerate(lines):
        if ln.startswith(f"## {sect}"):
            for nxt in lines[i + 1:]:
                if nxt.strip():
                    return [t.strip() for t in nxt.strip().rstrip(".").split(",")]
    raise BuildError(f"{BLOCK}: нет раздела {sect}")


def tickers(src: Src) -> list[str]:
    """TICKERS из `common/data.py` (архивный состав расчётов gl3v) — разбор AST, без импорта."""
    for node in ast.parse(src.text(DATA_PY)).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "TICKERS" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise BuildError(f"{DATA_PY}: нет TICKERS")


def archive17(src: Src) -> list[str]:
    """Архивные 17 по решению п. 6 (толкование (44)): код gl3v обязан совпасть со списком «табл. 2.1» блока."""
    code, blk = tickers(src), block_list(src, "6.1")
    if set(code) != set(blk):
        raise BuildError(f"состав gl3v {sorted(code)} ≠ список блока п. 6.1 {sorted(blk)}")
    return blk


def issuers(src: Src) -> dict[str, str]:
    """Тикер → название эмитента из примечания (5-й столбец) таблицы п. 4 SOSTAV_17.md: «…; название — X (подтвердить)» или «Сектор; X (подтвердить)»."""
    out = {}
    for ln in src.lines(SOSTAV):
        m = re.match(r"\| \d+ \| ([A-Z]+) \| [^|]*\| [^|]*\| ([^|]+) \|", ln)
        if m and ";" in m.group(2):
            nm = re.sub(r"^название\s*[—-]\s*", "", m.group(2).split(";", 1)[1].strip())
            out[m.group(1)] = re.sub(r"\s*\(подтвердить\)\s*$", "", nm).strip()
    return out


def names(src: Src) -> dict[str, tuple[str, str]]:
    """Тикер → (компания, сектор) из таблицы п. 4 SOSTAV_17.md (как есть, «нет в первоисточнике» сохраняется)."""
    out = {}
    for ln in src.lines(SOSTAV):
        m = re.match(r"\| \d+ \| ([A-Z]+) \| ([^|]*) \| ([^|]*) \|", ln)
        if m:
            out[m.group(1)] = (m.group(2).strip(), m.group(3).strip())
    return out
