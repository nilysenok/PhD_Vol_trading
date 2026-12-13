"""Тестировщик C8 (kodir-T): мутанты О1 (кадр), О2, О6 (M22 = √(X·L)), О8 (ядро ≠ LIN) для `t4c8.inputs` на реальных архивных единицах (dev ≤ 2021-12-31).

`check_*` проходит на честном коде и обязан упасть на подмене (`pytest.MonkeyPatch.context` — восстановление при выходе, № 43/52/110).
Подменённые единицы пишутся только в `tmp_path`; файлы данных не меняются."""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from models_v2.gl3v.t4c7 import inputs as I7
from models_v2.gl3v.t4c8 import inputs as I

BAD = (Exception, pytest.fail.Exception)


def caught(check, *patches):
    with pytest.MonkeyPatch.context() as m:
        for obj, name, val in patches:
            m.setattr(obj, name, val)
        try:
            check()
        except BAD:
            return
    raise AssertionError("мутант не пойман: проверка прошла на подложенной ошибке")


def raises(exc, fn):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"ожидался отказ {exc.__name__}")


# ---------- О1: ряды строки d, а не d + 1 ----------
def check_frame_rows_are_unit_rows_by_key(h=1):
    fr = I.frame(h)
    n5, n7 = I.SOURCES[h]
    u = I.load_unit(n7 or n5)
    key = u["key"][["date", "ticker"]].reset_index(drop=True)
    ser = u["series"]
    pos = {(str(a)[:10], b): i for i, (a, b) in enumerate(zip(key["date"], key["ticker"]))}
    ix = np.array([pos[(str(a)[:10], b)] for a, b in zip(fr["date"], fr["ticker"])])
    col = {1: "llin", 5: "lanc"}.get(h)
    if col:
        s = "LIN" if h == 1 else "ANC"
        assert np.array_equal(fr[col].to_numpy(), np.asarray(ser[s], float)[ix]), f"{col} строки d взят из другой строки единицы"
    assert fr["lb0"].shape == (len(fr),) and (fr["tp"] > fr["date"]).all()


def _series_next_row(orig):
    def f(u, name, n):
        return {k: np.r_[v[1:], v[-1]] for k, v in orig(u, name, n).items()}
    return f


def test_O1_honest_frame_series_by_key():
    check_frame_rows_are_unit_rows_by_key(1)
    check_frame_rows_are_unit_rows_by_key(5)


def test_O1_mutant_series_from_next_row_is_caught():
    caught(lambda: check_frame_rows_are_unit_rows_by_key(1), (I, "_series", _series_next_row(I._series)))
    caught(lambda: check_frame_rows_are_unit_rows_by_key(5), (I, "_series", _series_next_row(I._series)))


# ---------- О2: LIN и ANC — из архивной единицы с sha = PIN, не из живого FIX ----------
def _tampered_dir(tmp, name, series, delta):
    u = I.load_unit(name)
    u["series"][series] = np.asarray(u["series"][series], float) + delta
    for n in I.PIN_UNITS:
        if n != name:
            (tmp / n).write_bytes((I.T4 / n).read_bytes())
    (tmp / name).write_bytes(pickle.dumps(u))
    return tmp


def check_tampered_unit_refused(tmp, name, series, h):
    d = _tampered_dir(tmp, name, series, 1e-3)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(I, "T4", d)
        raises(I.NotFrozen, lambda: I.load_unit(name))
        raises(I.NotFrozen, lambda: I.frame(h))


def _load_without_sha(name):
    if name not in I.PIN_UNITS:
        raise I.NotFrozen(name)
    return pickle.loads((I.T4 / name).read_bytes())


def check_no_live_fix(h):
    def boom(_h):
        raise AssertionError("прочитан живой FIX")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(I7, "live_versions", boom)
        I.frame(h)


def test_O2_honest_substituted_lin_and_anc_refused(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    check_tampered_unit_refused(tmp_path / "a", "T4C7H1.unit_h1_O.pkl", "LIN", 1)
    check_tampered_unit_refused(tmp_path / "b", "T4C7H5.unit_h5_O.pkl", "ANC", 5)


def test_O2_mutant_unit_loaded_without_sha_is_caught(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    caught(lambda: check_tampered_unit_refused(tmp_path / "a", "T4C7H1.unit_h1_O.pkl", "LIN", 1), (I, "load_unit", _load_without_sha))
    caught(lambda: check_tampered_unit_refused(tmp_path / "b", "T4C7H5.unit_h5_O.pkl", "ANC", 5), (I, "load_unit", _load_without_sha))


def test_O2_honest_live_fix_is_not_read():
    for h in (1, 5, 22):
        check_no_live_fix(h)


def test_O2_mutant_frame_from_live_c7_is_caught():
    live = lambda h: I7.frame(h, "dev")                                            # кадр C7 читает живой FIX (`live_versions`)
    for h in (1, 5, 22):
        caught(lambda h=h: check_no_live_fix(h), (I, "c7_frame", live))


def check_anc_is_the_archive_series_not_recomputed():
    fr = I.frame(5)
    u = I.load_unit("T4C7H5.unit_h5_O.pkl")
    key = u["key"].reset_index(drop=True)
    anc = np.asarray(u["series"]["ANC"], float)
    got = fr.set_index([fr["date"].astype(str).str[:10], "ticker"])["lb0"]
    ref = dict(zip(zip(key["date"].astype(str).str[:10], key["ticker"]), anc))
    assert all(got.loc[k] == v for k, v in list(ref.items())[:2000]) and np.array_equal(np.sort(fr["lb0"].to_numpy()), np.sort(anc))
    assert not np.array_equal(fr["lb0"].to_numpy(), fr["lf0"].to_numpy()), "h5: B0 кадра взят как ядро F⁰, а не ANC (↺ K8A)"


def _anc_as_core(orig):
    def f(u, name, n):
        s = orig(u, name, n)
        if "ANC" in s:
            s = {**s, "ANC": s["F0"]}
        return s
    return f


def test_O2_honest_h5_base_is_anc_unit_series():
    check_anc_is_the_archive_series_not_recomputed()


def test_O2_mutant_anc_replaced_by_other_series_is_caught():
    caught(check_anc_is_the_archive_series_not_recomputed, (I, "_series", _anc_as_core(I._series)))


# ---------- О6: M22 = √(X·L): вес ½, без параметров ----------
def check_m_is_geometric_mean_of_x_and_l():
    for h in (5, 22):
        fr = I.frame(h)
        assert np.array_equal(fr["lm"].to_numpy(), 0.5 * (fr["lx"].to_numpy() + fr["ll"].to_numpy())), f"h{h}: lm ≠ ½(lx + ll)"
        assert np.allclose(np.exp(fr["lm"]) ** 2, np.exp(fr["lx"]) * np.exp(fr["ll"]), rtol=1e-12, atol=0)


def _lm_weight(orig, w):
    def f(h):
        out = orig(h)
        return out.assign(lm=w * out["lx"] + (1 - w) * out["ll"])
    return f


def test_O6_honest_channel_m_is_equal_pool():
    check_m_is_geometric_mean_of_x_and_l()


def test_O6_mutant_m_weight_not_half_is_caught():
    caught(check_m_is_geometric_mean_of_x_and_l, (I, "c7_frame", _lm_weight(I.c7_frame, 0.6)))


# ---------- О8: контроль HHk — ядро F⁰ без поправки C7, не LIN ----------
def check_kernel_is_not_lin():
    fr = I.frame(1)
    u = I.load_unit("T4C7H1.unit_h1_O.pkl")
    assert np.array_equal(np.sort(np.asarray(u["series"]["F0"], float)), np.sort(fr["lf0"].to_numpy())) or np.allclose(np.sort(np.asarray(u["series"]["F0"], float)), np.sort(fr["lf0"].to_numpy()), rtol=0, atol=1e-12)
    assert np.abs(fr["lf0"] - fr["llin"]).max() > 1e-3 and not np.array_equal(fr["lf0"].to_numpy(), fr["llin"].to_numpy()), \
        "ядро F⁰ совпало с LIN: контроль HHk содержит проверяемую поправку"


def _f0_is_lin(orig):
    def f(h):
        out = orig(h)
        return out.assign(lf0=out["llin"]) if h == 1 else out
    return f


def test_O8_honest_kernel_differs_from_lin():
    check_kernel_is_not_lin()


def test_O8_mutant_kernel_replaced_by_lin_is_caught():
    caught(check_kernel_is_not_lin, (I, "frame", _f0_is_lin(I.frame)))
