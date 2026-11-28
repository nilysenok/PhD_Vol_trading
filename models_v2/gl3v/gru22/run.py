"""Генератор листа Р5-GRU: `python3 -m models_v2.gl3v.gru22.run --write | --check`.

`--write` строит таблицы из сохранённых рядов h22 и пишет `docs/otchety/gl3v/M7/GRU_H22/GRU22_*.csv`, `GRU22_INPUTS.json`, `PRICHINY.md`.
`--check` ничего не пишет: пересчитывает, сверяет с файлами (числа — rtol 1e-9), sha входов и кода, PIT КЛ1 и воспроизведение KAL_OSN.
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from ..common.m17_series import ROOT
from . import load, pitchk, render, tables, tail

OUT = ROOT / "docs/otchety/gl3v/M7/GRU_H22"
CODE = sorted((ROOT / "models_v2/gl3v/gru22").glob("*.py")) + [ROOT / "models_v2/gl3v/kal/pit.py", ROOT / "models_v2/gl3v/kal/calc.py"]
NAMES = ("decomp", "years", "regimes", "quarters", "tickers", "calib", "c_by_year", "behav", "leak_sens", "excl", "tick2022")
FILES = {n: f"GRU22_{n.upper()}.csv" for n in NAMES} | {"tail2022": "GRU22_TAIL2022.csv", "pit": "GRU22_PIT.csv", "repro": "GRU22_REPRO.csv"}
INPUTS = OUT / "GRU22_INPUTS.json"
MD = OUT / "PRICHINY.md"


def code_sha() -> str:
    return hashlib.sha256("\n".join(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in CODE).encode()).hexdigest()


def build() -> tuple[dict, str]:
    fr, paths = load.load_all()
    V = tables.prep(fr, load.aux())
    T = {n: getattr(tables, n)(V) for n in NAMES}
    T["tail2022"] = tail.tail2022(V)
    pit = []
    for m in load.MODELS:
        for mode, lead in (("честный", 0), ("мутант пул +31 д", pitchk.LEAD)):
            pit.append({"model": m, "mode": mode, **pitchk.pit_check(V[(m, "raw")][0], m, lead)})
    T["pit"] = pd.DataFrame(pit)
    T["repro"] = pd.DataFrame(pitchk.reproduce(V), columns=["cell", "mine", "kal_osn", "abs_diff"])
    return T, load.inputs_sha(paths)


def write() -> int:
    T, sha = build()
    text = render.render(T)
    OUT.mkdir(parents=True, exist_ok=True)
    for n, fn in FILES.items():
        T[n].to_csv(OUT / fn, index=False)
    INPUTS.write_text(json.dumps({"inputs_sha": sha, "code_sha": code_sha()}, indent=1) + "\n", encoding="utf-8")
    MD.write_text(text, encoding="utf-8")
    print(f"записано {len(FILES)} таблиц, PRICHINY.md; inputs_sha {sha[:12]}")
    return 0


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True):
                return False
        elif not (a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()).all():
            return False
    return True


def check() -> int:
    T, sha = build()
    bad = []
    saved = json.loads(INPUTS.read_text(encoding="utf-8"))
    if saved["inputs_sha"] != sha:
        bad.append("sha входов изменился")
    if saved["code_sha"] != code_sha():
        bad.append("sha кода изменился")
    for n, fn in FILES.items():
        if not _same(T[n], pd.read_csv(OUT / fn)):
            bad.append(f"{fn}: расхождение с пересчётом")
    if render.render(T) != MD.read_text(encoding="utf-8"):
        bad.append("PRICHINY.md расходится с таблицами")
    ph = T["pit"]
    if ph.loc[ph["mode"] == "честный", "max_abs_diff"].max() != 0.0:
        bad.append("PIT КЛ1: честный множитель зависит от будущего")
    if not (ph.loc[ph["mode"] != "честный", "max_abs_diff"] > 0).all():
        bad.append("PIT: мутант не ловится")
    if T["repro"]["abs_diff"].max() >= 1e-9:
        bad.append("воспроизведение KAL_OSN > 1e-9")
    print("воспроизведение KAL_OSN: максимум", f"{T['repro']['abs_diff'].max():.2e}", "| PIT КЛ1: честный", ph.loc[ph["mode"] == "честный", "max_abs_diff"].max())
    print("ПРОВЕРКА ПРОЙДЕНА" if not bad else "ПРОВАЛЕНО: " + "; ".join(bad))
    return 1 if bad else 0


def main(argv: list) -> int:
    if argv == ["--write"]:
        return write()
    if argv == ["--check"]:
        return check()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
