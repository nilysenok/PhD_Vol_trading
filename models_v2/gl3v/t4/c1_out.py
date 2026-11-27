"""Цикл 1 гибрида: идентификаторы, реестр, пути выходов (запись только новых файлов; перезапись отказана).

Пути: C1_DOC (по умолчанию docs/otchety/gl3v/T4/C1), C1_DATA (data/regen/gl3v/T4) — переопределяются переменными окружения для проб в scratchpad.
Идентификатор пары: `T4.<ступень>[.C].h<h>`; ряд — `<id>.parquet` (date, ticker, rv, f), шкала С — суффикс `.C`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import reestr

ROOT = Path(__file__).resolve().parents[3]
DOC = Path(os.environ.get("C1_DOC", ROOT / "docs/otchety/gl3v/T4/C1"))
DATA = Path(os.environ.get("C1_DATA", ROOT / "data/regen/gl3v/T4"))
CARD = ROOT / "docs/otchety/gl3v/T4/C1_CARD.md"
H = (1, 5, 22)
STAGES_O = ["B0", "V1c", "P1", "P1e", "P1h", "L1", "L2", "F", "C1"]
STAGES_C = ["B0", "V1c", "P1", "P1e", "P1h", "X1", "X1n", "L1", "L2", "W1", "W1n", "W1s", "W1p", "U1", "U1o", "D1", "D1r", "G1", "F", "C1", "C2"]
STAGES_ALL = [s for s in STAGES_C if s != "V1c"] + ["V1c"]
V7_ID = "T4.V7"


def sid(name: str, scale: str, branch: str = "fail") -> str:
    """Имя ступени с суффиксом шкалы: при ветке «ворота провалены» шкала С — `.C`."""
    return f"T4.{name}" + (".C" if scale == "C" and branch == "fail" else "")


def scales(branch: str) -> list:
    """Ветка ворот П-1: fail — шкала О (P, L) + шкала С (все ступени); pass — шкала О (все ступени)."""
    return [("O", STAGES_O), ("C", STAGES_C)] if branch == "fail" else [("O", STAGES_C)]


def card_sha() -> str:
    return hashlib.sha256(CARD.read_bytes()).hexdigest()


CODE_FILES = ("c1_data.py", "c1_m10.py", "c1_fit.py", "c1_stage.py", "c1_r1.py", "c1_ladder.py", "c1_final.py", "c1_out.py", "c1_run.py")


def code_sha() -> str:
    """sha256 расчётных модулей цикла 1 (отчёт `c1_rep` и проверка `c1_pit` в хэш не входят; wa_filt — в sha склада M10)."""
    d = Path(__file__).parent
    return hashlib.sha256(b"".join((d / f).read_bytes() for f in CODE_FILES)).hexdigest()


def abl_id(stage: str, scale: str, branch: str = "fail") -> str:
    return f"T4.Fabl-{stage}" + (".C" if scale == "C" and branch == "fail" else "")


def register_abl(chain: list, h: int, scale: str, branch: str) -> list:
    """Регистрация абляций «F без ступени» (≤ 6 на горизонт) ДО их расчёта: ступени цепочки по порядку."""
    ids = []
    for nm in chain[:6]:
        i = abl_id(nm, scale, branch)
        spec = {"id": i, "h": h, "dropped": nm, "chain": chain, "card": card_sha()[:8]}
        reestr.register(i, "T4", "C1", "dev", code_sha(), params_sha(spec), note=f"role=abl;card={card_sha()[:8]};scale={scale}", h=h)
        ids.append((nm, i))
    return ids


def params_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def all_ids(branch: str) -> list:
    out = [(sid(s, sc, branch), sc) for sc, stages in scales(branch) for s in stages]
    return out + [(V7_ID, "-")]


def register_all(branch: str) -> int:
    cs, cd, n = code_sha(), card_sha()[:8], 0
    for i, sc in all_ids(branch):
        for h in H:
            spec = {"id": i, "h": h, "branch": branch, "scale": sc, "rule": "R1", "card": cd}
            note = f"role={'reserved' if i == V7_ID else 'select'};card={cd};scale={sc}"
            reestr.register(i, "T4", "C1", "dev", cs, params_sha(spec), note=note, h=h)
            n += 1
    return n


def registered_ids() -> set:
    return {(r["id"], r["h"]) for r in reestr.read() if r["kind"] == "reg" and r["team"] == "T4" and r["cycle"] == "C1"}


def check_reg(branch: str) -> list:
    """Проблемы: незарегистрированные пары; результат раньше регистрации (по порядку строк реестра, поиск по id)."""
    rows, probs, seen = reestr.read(), [], {}
    for k, r in enumerate(rows):
        if r["team"] == "T4" and r["cycle"] == "C1":
            key = (r["id"], r["h"])
            if r["kind"] == "reg":
                seen[key] = k
            elif key not in seen:
                probs.append(f"результат до регистрации: {key}")
    reg = registered_ids()
    probs += [f"не зарегистрировано: {i} h={h}" for i, _ in all_ids(branch) for h in map(str, H) if (i, h) not in reg]
    return probs


def write_new(df: pd.DataFrame, path: Path, **kw) -> None:
    """Запись только нового файла."""
    if Path(path).exists():
        raise FileExistsError(f"{path}: файл существует — перезапись отказана")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(".parquet"):
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False, **kw)


def write_text_new(text: str, path: Path) -> None:
    if Path(path).exists():
        raise FileExistsError(f"{path}: файл существует — перезапись отказана")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
