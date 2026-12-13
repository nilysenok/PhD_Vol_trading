"""Р3-M7T: реальные ряды GJR, LSTM, GRU — числа `GJR3_*`/`NN3_*` и `SVOD.md` против независимого пересчёта из сохранённых рядов; `--check` ничего не пишет.

Независимый пересчёт — своя функция QLIKE (rv/f − ln(rv/f) − 1) и среднее по бумагам, без `evalq`/`m17`. Чтение рядов — только `data/regen/gl3v/M7`.
Мутант проверки — искажённый текст SVOD (одно число) — обязан ронять сверку.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import gl3v_m7t_helpers as H

DOC = H.ROOT / "docs/otchety/gl3v"
M7 = DOC / "M7"
OUT = H.ROOT / "data/regen/gl3v/M7"
SVOD = DOC / "SVOD/SVOD.md"
MODELS = {"GJR-GARCH": ("gjrz", "GJRZ"), "LSTM": ("lstm", "LSTM"), "GRU": ("gru", "GRU")}
WIN = {"тест 2019": 5, "full 2017–2025": 6}                    # столбец SVOD: М17 тест 2019 / М17 full
D1_COL = 7


def _num(s: str) -> float:
    return float(s.split()[0].replace(",", "."))


def svod_rows(text: str) -> dict:
    out = {}
    for ln in text.splitlines():
        c = [x.strip() for x in ln.split("|")]
        if len(c) > 8 and c[1] in MODELS and c[2].startswith("h="):
            out[(c[1], int(c[2][2:]))] = c
    return out


def indep_m17(name: str, h: int, years) -> float:
    d = pd.read_parquet(OUT / f"M7-{name}-full_h{h}.parquet", columns=["date", "ticker", "y", "f"])
    d = d[(d["y"] > 0) & pd.to_datetime(d["date"]).dt.year.isin(list(years))]
    q = d["y"] / d["f"] - np.log(d["y"] / d["f"]) - 1
    return float(q.groupby(d["ticker"]).mean().mean())


def csv_rows(model: str) -> pd.DataFrame:
    return pd.read_csv(M7 / ("GJR3_ROWS.csv" if model == "GJR-GARCH" else "NN3_ROWS.csv"))


def _svod_vs_csv(text: str) -> list:
    bad, rows = [], svod_rows(text)
    assert len(rows) == 9, sorted(rows)
    for (model, h), c in rows.items():
        key = MODELS[model][0]
        t = csv_rows(model)
        for win, col in WIN.items():
            v = float(t[(t["window"] == win) & (t["h"] == h) & (t["series"] == key)]["m17"].iloc[0])
            if f"{v:.3f}".replace(".", ",") != f"{_num(c[col]):.3f}".replace(".", ","):
                bad.append((model, h, win, v, c[col]))
        v = float(t[(t["window"] == "full 2017–2025") & (t["h"] == h) & (t["series"] == key)]["d1"].iloc[0])
        if abs(v - _num(c[D1_COL])) > 5.1e-4:
            bad.append((model, h, "D1", v, c[D1_COL]))
    return bad


def test_svod_equals_csv_tables():
    assert _svod_vs_csv(SVOD.read_text(encoding="utf-8")) == []


def test_svod_check_catches_substituted_number():
    text = SVOD.read_text(encoding="utf-8")
    row = next(ln for ln in text.splitlines() if ln.startswith("| GJR-GARCH | h=1 "))
    assert row.count("| 0,415 |") == 1
    assert _svod_vs_csv(text.replace(row, row.replace("| 0,415 |", "| 0,451 |"))) != []


@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("h", [1, 5, 22])
def test_test2019_independent_recompute(model, h):
    key, name = MODELS[model]
    own = indep_m17(name, h, (2019,))
    t = csv_rows(model)
    got = float(t[(t["window"] == "тест 2019") & (t["h"] == h) & (t["series"] == key)]["m17"].iloc[0])
    assert abs(own - got) < 1e-9, (own, got)
    assert f"{own:.3f}".replace(".", ",") == f"{_num(svod_rows(SVOD.read_text(encoding='utf-8'))[(model, h)][5]):.3f}".replace(".", ",")


@pytest.mark.parametrize("h", [1, 5, 22])
def test_gjr_full_independent_recompute(h):
    own = indep_m17("GJRZ", h, range(2017, 2026))
    t = csv_rows("GJR-GARCH")
    got = float(t[(t["window"] == "full 2017–2025") & (t["h"] == h) & (t["series"] == "gjrz")]["m17"].iloc[0])
    assert abs(own - got) < 1e-9, (own, got)


def test_independent_recompute_mutant_sign_caught():
    d = pd.read_parquet(OUT / "M7-GJRZ-full_h1.parquet", columns=["date", "ticker", "y", "f"])
    d = d[(d["y"] > 0) & (pd.to_datetime(d["date"]).dt.year == 2019)]
    wrong = d["y"] / d["f"] + np.log(d["y"] / d["f"]) - 1
    assert abs(float(wrong.groupby(d["ticker"]).mean().mean()) - indep_m17("GJRZ", 1, (2019,))) > 1e-3


# ---------- --check ничего не пишет ----------
def snap(roots) -> dict:
    out = {}
    for r in roots:
        for dp, _, fs in os.walk(r):
            for f in fs:
                p = os.path.join(dp, f)
                st = os.stat(p)
                out[p] = (st.st_size, st.st_mtime_ns)
    return out


# Каталоги, куда пишут проверяемые модули (`DOC` = M7 у всех шести; ряды — `OUT`). Весь `docs/otchety/gl3v` не снимается: там общие файлы (`REESTR.csv`, `ZAPUSKI.csv`, отчёты других листов),
# которые параллельные листы дописывают в любую минуту (класс № 185, 222 (г), 224 (г)) — красное от чужой записи не доказывает запись модулем.
WATCH = [M7, OUT]
MODS = ["gjr3_report", "nn3_report", "gjr_daily", "gjr_close", "nn_close", "gjr_nn_years"]


def _run(mod, *args):
    return subprocess.run([sys.executable, "-W", "ignore", "-m", f"models_v2.gl3v.m7z.{mod}", *args], cwd=H.ROOT, capture_output=True, text=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})


def test_check_writes_nothing_and_is_green():
    before = snap(WATCH)
    for m in MODS:
        r = _run(m, "--check")
        assert r.returncode == 0, (m, r.stdout[-400:], r.stderr[-400:])
    assert snap(WATCH) == before, "--check изменил файлы"


@pytest.mark.parametrize("arg", ["--chek", "--help", "--check-all"])
def test_unknown_flag_refuses_without_write(arg):
    before = snap(WATCH)
    for m in MODS:
        r = _run(m, arg)
        assert r.returncode != 0, (m, arg)
    assert snap(WATCH) == before


def test_no_args_refuses_without_write():
    before = snap(WATCH)
    for m in MODS:
        assert _run(m).returncode != 0, m
    assert snap(WATCH) == before


def _nowrite_case(mod, tmp_path):
    d = tmp_path / "M7"
    shutil.copytree(M7, d)
    saved = (mod.DOC, mod.FREEZE)
    mod.DOC, mod.FREEZE = d, d / "GJRD_FREEZE.json"
    try:
        before = snap([d])
        mod.main(["--check"])
        assert snap([d]) == before, "--check записал файл"
    finally:
        mod.DOC, mod.FREEZE = saved


def test_check_nowrite_detector_and_mutant_caught(tmp_path):
    _nowrite_case(H.real("gjr_daily"), tmp_path / "a")
    with pytest.raises(AssertionError):
        _nowrite_case(H.mutant("gjr_daily", "def cmd_check() -> int:\n", "def cmd_check() -> int:\n    cmd_write()\n"), tmp_path / "b")
