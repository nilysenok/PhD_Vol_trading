"""Р4-T4C3: цель и решение цикла 3 — только шкала О (толкование (48)); режим r — PIT; чтение full не заходит за 2025-12-31.

Мутации: «шкала С вместо О в цели» (применение `to_scale_c` / `rvc_map` / `make_channels` в пакете — статический сканер + боевое слияние состояний меняет y);
режим r со сдвигом вперёд (`shift(-1)`) и со скользящим окном, включающим будущее; чтение t⁺ ≥ 2026.
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4c3_helpers import PKG, caught, mutant, real, synth

FR = real("frame")
BANNED = ("to_scale_c", "rvc_map", "make_channels")


def scale_c_uses(src: str) -> list:
    """Имена шкалы С в коде (вызовы, импорты, атрибуты); комментарии и строки документации не считаются."""
    bad = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Attribute) and n.attr in BANNED or isinstance(n, ast.Name) and n.id in BANNED:
            bad.append(getattr(n, "attr", None) or n.id)
        if isinstance(n, ast.ImportFrom) and any(a.name in BANNED for a in n.names):
            bad += [a.name for a in n.names if a.name in BANNED]
    return bad


def test_package_never_uses_scale_c_target():
    for p in sorted(PKG.glob("*.py")):
        assert not scale_c_uses(p.read_text(encoding="utf-8")), f"{p.name}: шкала С в цели цикла 3"


def test_scale_c_mutant_is_caught_by_scanner():
    src = (PKG / "frame.py").read_text(encoding="utf-8").replace("out = fr.merge(", "fr = D.to_scale_c(fr, M.rvc_map(m10))\n    out = fr.merge(", 1)
    assert scale_c_uses(src), "сканер не видит подмену цели на шкалу С"
    assert re.search(r"to_scale_c", src)


def _m10(fr: pd.DataFrame) -> pd.DataFrame:
    """Склад-образец: по строке на (дата, бумага) кадра; rvc — функция цены (известна на закрытии d)."""
    rng = np.random.default_rng(2)
    m = fr[["date", "ticker"]].copy()
    m["rvc"] = np.exp(rng.normal(-8, 0.3, len(m)))
    m["xD"], m["xDr"] = rng.normal(size=len(m)), rng.normal(size=len(m))
    return m


def test_with_state_keeps_target_and_keys():
    fr = synth(0).drop(columns=["r", "xD", "xDr"])
    out = FR.with_state(fr, _m10(fr))
    assert np.array_equal(out["y"].to_numpy(), fr["y"].to_numpy()) and len(out) == len(fr)
    dup = pd.concat([_m10(fr), _m10(fr).iloc[:5]])
    with pytest.raises(RuntimeError):
        FR.with_state(fr, dup)


def test_regime_is_pit_known_answer_and_mutations_caught():
    fr = synth(0).drop(columns=["r", "xD", "xDr"])
    m = _m10(fr)
    r = FR.regime(fr, m)
    assert np.isnan(r[: 1]).all() and np.isfinite(r).sum() > len(r) // 2
    t = "AAA"
    s = m[m["ticker"] == t].set_index("date")["rvc"].sort_index()
    d = fr[fr["ticker"] == t]["date"].iloc[100]
    last5, last22 = s.loc[:d].iloc[-5:].mean(), s.loc[:d].iloc[-22:].mean()
    got = r[((fr["ticker"] == t) & (fr["date"] == d)).to_numpy()][0]
    assert np.isclose(got, np.log(last5 / last22)), "режим = ln(RV_5/RV_22) по сессиям до d включительно"
    cut = fr["date"].iloc[len(fr) // 2]
    m2 = m.assign(rvc=np.where(m["date"] > cut, 1.0, m["rvc"]))
    r2 = FR.regime(fr, m2)
    before = (fr["date"] <= cut).to_numpy()
    assert np.array_equal(r[before], r2[before], equal_nan=True), "будущее склада меняет режим прошлого"

    def future(mod):
        rr, rr2 = mod.regime(fr, m), mod.regime(fr, m2)
        assert np.array_equal(rr[before], rr2[before], equal_nan=True)
    shifted = mutant("frame", ("r = np.log(s.rolling(5).mean() / s.rolling(22).mean())", "r = np.log(s.rolling(5).mean() / s.rolling(22).mean()).shift(-1)"), tag="regime_shift_fwd")
    centered = mutant("frame", ("s.rolling(5).mean()", "s.rolling(5, center=True).mean()"), tag="regime_centered")
    for mod, tag in ((shifted, "сдвиг вперёд"), (centered, "окно с будущим")):
        assert caught(future, mod), f"режим: {tag} не пойман"


def _write(tmp_path) -> Path:
    d = pd.DataFrame({"date": pd.to_datetime(["2025-12-29", "2025-12-30", "2025-12-31", "2026-01-05", "2024-05-06"]), "ticker": "AAA",
                      "tp": pd.to_datetime(["2025-12-30", "2026-01-05", "2026-01-06", "2026-01-06", "2024-05-07"]), "rv": [1e-4, 2e-4, 3e-4, 4e-4, 5e-4], "f_s0": 1e-4})
    p = tmp_path / "H.parquet"
    d.to_parquet(p, index=False)
    return p


def _read(mod, tmp_path, monkeypatch):
    p = _write(tmp_path)
    monkeypatch.setattr(mod, "role_files", lambda h, role: [p])
    return mod.read_role(5, "H")


def test_full_reading_filters_dates_and_tplus_at_read(tmp_path, monkeypatch):
    """Строки с датой или t⁺ позже 2025-12-31 не возвращаются, их факт (RV 2026) не попадает в кадр."""
    out = _read(FR, tmp_path, monkeypatch)
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2024-05-06", "2025-12-29"] and 4e-4 not in set(out["y"]) and 2e-4 not in set(out["y"])
    mut = mutant("frame", ('flt = [("date", "<=", cut), ("date", ">=", FROM)] + ([(tp, "<=", cut)] if tp else [])', 'flt = [("date", ">=", FROM)]'), tag="read_past_2025")
    assert len(_read(mut, tmp_path, monkeypatch)) > len(out), "мутант без фильтра не отличим: чтение за границей не поймано"
