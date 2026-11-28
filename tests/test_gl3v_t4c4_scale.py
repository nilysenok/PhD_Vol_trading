"""Р4-T4C4a: цель цикла 4 — только шкала О (факт ряда H, толкование (48)); шкала С допустима лишь как источник состояний.

Мутации: «шкала С в цели» — (1) применение `to_scale_c` / `rvc_map` / `make_channels` / `with_states` / `scale_o` в пакете (статический сканер), (2) подмена цели кадра на RV основной сессии
(`y` × множитель шкалы С) — `check_target` обязан отказать, (3) мутант `check_target` без сравнения значений пропускает подмену — тест его ловит, (4) боевой `run.prepare` не проходит с подменённой целью.
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c2 import chan as C2
from tests.gl3v_t4c4_helpers import PKG, caught, mutant, real, synth

FR, RUN = real("frame"), real("run")
BANNED = ("to_scale_c", "rvc_map", "make_channels", "with_states", "scale_o")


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
        assert not scale_c_uses(p.read_text(encoding="utf-8")), f"{p.name}: шкала С в цели цикла 4"


def test_scanner_catches_scale_c_mutant():
    src = (PKG / "frame.py").read_text(encoding="utf-8").replace("out = fr.merge(", "fr = D.to_scale_c(fr, M.rvc_map(m10))\n    out = fr.merge(", 1)
    assert scale_c_uses(src), "сканер не видит подмену цели на шкалу С"
    assert scale_c_uses("from models_v2.gl3v.t4c2 import frame2\nx = frame2.with_states(fr, 'C', m)"), "with_states не пойман"


def refuses(call) -> bool:
    """True, если вызов отказал `SpecMismatch` (отказ другого типа — ошибка теста)."""
    try:
        call()
    except C2.SpecMismatch:
        return True
    return False


def _frame_and_ref():
    fr = synth(0)
    ref = fr[["date", "ticker", "y"]].copy()
    return fr, ref


def test_check_target_accepts_same_target_and_refuses_scale_c():
    fr, ref = _frame_and_ref()
    assert FR.check_target(fr, ref) == len(fr)
    scaled = fr.assign(y=fr["y"] * 0.83)  # RV основной сессии (шкала С) ниже RV панели: множитель ≠ 1
    with pytest.raises(C2.SpecMismatch):
        FR.check_target(scaled, ref)
    one = fr.assign(y=np.where(np.arange(len(fr)) == 7, fr["y"] * 1.0000001, fr["y"]))
    with pytest.raises(C2.SpecMismatch):
        FR.check_target(one, ref)


def test_check_target_mutant_without_value_comparison_is_caught():
    fr, ref = _frame_and_ref()
    scaled = fr.assign(y=fr["y"] * 0.83)
    mut = mutant("frame", ("or not np.array_equal(k[\"y\"].to_numpy(), k[\"y_ref\"].to_numpy())", ""), tag="no_value_check")

    def honest(mod):
        assert refuses(lambda: mod.check_target(scaled, ref)), "check_target пропустил цель шкалы С"
    honest(FR)
    assert caught(honest, mut), "мутант без сравнения значений цели пропускает шкалу С: тест его не ловит"


def test_real_dev_frame_target_is_raw_rv_of_series_h():
    """Боевой кадр h1 (dev): `y` побитно равен факту ряда H из файла (без множителя шкалы С)."""
    fr = FR.base_frame(1, "dev")
    raw = pd.read_parquet(FR.CH.ROOT / FR.CH.SPEC4[1, "H"][0], columns=["date", "ticker", "rv"])
    raw["date"] = pd.to_datetime(raw["date"])
    k = fr[["date", "ticker", "y"]].merge(raw, on=["date", "ticker"])
    assert len(k) == len(fr) and np.array_equal(k["y"].to_numpy(), k["rv"].to_numpy())


def _patched_prepare(monkeypatch, scale: float):
    """`run.prepare` без чтения реальных рядов: кадр синтетический, цель умножена на `scale`, эталонная цель — исходная."""
    fr = synth(0)
    base = fr[["date", "ticker", "tp", "y", "lh", "lx", "ll", "lx42", "ll42"]].assign(y=fr["y"] * scale)
    ref = fr[["date", "ticker", "y"]]
    monkeypatch.setattr(RUN.M, "build", lambda: pd.DataFrame())
    monkeypatch.setattr(RUN.FR4, "base_frame", lambda h, scope: base)
    monkeypatch.setattr(RUN.FR4, "with_aux", lambda f, h, cut, tpc=None: f.assign(ls=0.0, lr=0.0))
    monkeypatch.setattr(RUN.FR3, "with_state", lambda f, m: f.assign(xD=0.0, xDr=0.0, r=0.0))
    monkeypatch.setattr(RUN.FR3, "hist_of", lambda m: {})
    monkeypatch.setattr(RUN.FR4, "target_ref", lambda h, cut, tpc=None: ref)
    monkeypatch.setattr(RUN.S1, "steps_of", lambda f: [])
    return RUN.prepare(5, "dev")


def test_run_prepare_refuses_scale_c_target_and_accepts_raw(monkeypatch):
    fr, steps, ch, hist = _patched_prepare(monkeypatch, 1.0)
    assert len(fr) and set(ch["geo"]) == {"H", "X", "L"}
    with pytest.raises(C2.SpecMismatch):
        _patched_prepare(monkeypatch, 0.83)


def test_run_prepare_mutant_without_check_is_caught(monkeypatch):
    src = (PKG / "run.py").read_text(encoding="utf-8")
    assert src.count("FR4.check_target(fr, FR4.target_ref(h, cut, tpc))") == 1, "строка проверки цели изменилась: обновить тест"
    mut = mutant("run", ("    FR4.check_target(fr, FR4.target_ref(h, cut, tpc))\n", ""), tag="prepare_no_check")

    def honest(mod):
        monkeypatch.setattr(mod.M, "build", lambda: pd.DataFrame())
        monkeypatch.setattr(mod.FR4, "base_frame", lambda h, scope: base)
        monkeypatch.setattr(mod.FR4, "with_aux", lambda f, h, cut, tpc=None: f.assign(ls=0.0, lr=0.0))
        monkeypatch.setattr(mod.FR3, "with_state", lambda f, m: f.assign(xD=0.0, xDr=0.0, r=0.0))
        monkeypatch.setattr(mod.FR3, "hist_of", lambda m: {})
        monkeypatch.setattr(mod.FR4, "target_ref", lambda h, cut, tpc=None: ref)
        monkeypatch.setattr(mod.S1, "steps_of", lambda f: [])
        assert refuses(lambda: mod.prepare(5, "dev")), "prepare принял цель шкалы С"
    fr = synth(0)
    base = fr[["date", "ticker", "tp", "y", "lh", "lx", "ll", "lx42", "ll42"]].assign(y=fr["y"] * 0.83)
    ref = fr[["date", "ticker", "y"]]
    honest(RUN)
    assert caught(honest, mut), "боевой prepare без проверки цели не пойман"
