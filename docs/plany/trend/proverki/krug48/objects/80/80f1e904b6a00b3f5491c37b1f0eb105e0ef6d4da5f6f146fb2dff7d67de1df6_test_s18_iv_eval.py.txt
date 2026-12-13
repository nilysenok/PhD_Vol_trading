"""S-IV-EVAL (`S_IV_SPEC.md` разд. 7), тестировщик: известные ответы QLIKE и Δ (знак, база процентов), QLIKE окна без обрезки (№ 160), формулировки (№ 125/140/158, IV-M15),
множество дат = `rck.parquet` и отказы `load_inputs`. Синтетика; боевые данные и ряды IV не читаются, ничего не пишется."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import iv_eval_cfg as C
from models_v2.s18 import iv_eval_tab as T


def ell(r):
    return r - math.log(r) - 1.0


def series(n=240, seed=5):
    """12 рядов: S-IV — отношение RV/F = 1,5, S-IVC и остальные — 2,0 (кроме S-IVP = 1,8); RV = 1."""
    rv = np.ones(n)
    ratio = {k: 2.0 for k in C.SHOWN}
    ratio.update({"S-IV": 1.5, "S-IVP": 1.8, "S-RCK": 2.0})
    F = {k: rv / r for k, r in ratio.items()}
    tp = pd.bdate_range("2018-01-04", periods=n)
    return rv, tp, F, T.losses(rv, F)


def test_qlike_known_answer_ratio_and_no_trimming():
    rv, tp, F, ls = series()
    assert np.allclose(ls["S-IV"], ell(1.5), rtol=0, atol=1e-15) and np.allclose(ls["S-RCK"], ell(2.0), rtol=0, atol=1e-15)
    rv2, F2 = rv.copy(), {k: v.copy() for k, v in F.items()}
    rv2[7] = 50.0                                   # выброс: потеря большая, обрезки нет
    ls2 = T.losses(rv2, F2)
    t = T.table(rv2, tp, F2, ls2).set_index("series")
    assert t.loc["S-RCK", "qlike"] == pytest.approx((ell(2.0) * 239 + ell(50.0 / (1 / 2.0))) / 240, rel=1e-13)
    assert t.loc["S-RCK", "qlike"] == pytest.approx(float(ls2["S-RCK"].mean()), rel=1e-14)


def test_delta_sign_and_percent_base_known_answer():
    rv, tp, F, ls = series()
    t = T.table(rv, tp, F, ls).set_index("series")
    want = 100.0 * (ell(1.5) - ell(2.0)) / ell(2.0)
    assert t.loc["S-IV", "d_S-IVC_pct"] == pytest.approx(want, rel=1e-12) and want < 0           # лучше ⇒ минус
    assert t.loc["S-IV", "d_S-RCK_pct"] == pytest.approx(want, rel=1e-12)
    assert t.loc["S-IV", "d_S-IVP_pct"] == pytest.approx(100.0 * (ell(1.5) - ell(1.8)) / ell(1.8), rel=1e-12)
    assert t.loc["S-IVP", "d_S-IV_pct" if "d_S-IV_pct" in t else "d_S-IVC_pct"] == pytest.approx(100.0 * (ell(1.8) - ell(2.0)) / ell(2.0), rel=1e-12)
    assert t.loc["S-IVC", "d_S-IVC_pct"] == 0.0 and t.loc["S-IVC", "d_S-RCK_pct"] == 0.0     # ряд к самому себе / равному


def test_percent_base_is_denominator_not_candidate():     # мутация: база процентов = QLIKE кандидата
    rv, tp, F, ls = series()
    t = T.table(rv, tp, F, ls).set_index("series")
    wrong = 100.0 * (ell(1.5) - ell(2.0)) / ell(1.5)
    assert abs(t.loc["S-IV", "d_S-RCK_pct"] - wrong) > 1.0


def test_table_has_12_series_first_last_tplus_and_n():
    rv, tp, F, ls = series()
    t = T.table(rv, tp, F, ls)
    assert tuple(t["series"]) == C.SHOWN and len(C.SHOWN) == 12 and set(t["n"]) == {240}
    assert set(t["first_tplus"]) == {str(tp.min().date())} and set(t["last_tplus"]) == {str(tp.max().date())}


VERDICT_GRID = [(-0.1, 0.01, 0.01, True), (-0.1, 0.049999, 0.049999, True), (-0.1, 0.05, 0.01, False), (-0.1, 0.01, 0.05, False),
                (-0.1, 0.5, 0.5, False), (0.0, 0.001, 0.001, False), (0.3, 0.001, 0.001, False), (float("nan"), 0.001, 0.001, False)]


def verdict_problems(fn) -> list:
    bad = []
    for d, ph, ps, conf in VERDICT_GRID:
        v = fn(d, ph, ps, "S-RCK")
        better = d < 0
        if conf != v.startswith("лучше S-RCK; подтверждено"):
            bad.append("подтверждение при Δ=%s, p Холма=%s, p SPA=%s: «%s»" % (d, ph, ps, v))
        if better and not conf and not v.startswith("численно лучше S-RCK; не подтверждено"):
            bad.append("Δ<0 без подтверждения: «%s»" % v)
        if not better and not v.startswith("численно не лучше S-RCK; не подтверждено"):
            bad.append("Δ=%s прочитано как «лучше»: «%s»" % (d, v))
        if "эквивалентно" in v:
            bad.append("«эквивалентно»")
    return bad


def test_verdict_honest_is_clean():
    assert verdict_problems(T.verdict) == []


@pytest.mark.parametrize("name,fn", [
    ("порог ≤ 0,05", lambda d, ph, ps, b: T.verdict(d, min(ph, 0.04999) if ph <= 0.05 else ph, ps, b)),
    ("только Холм", lambda d, ph, ps, b: T.verdict(d, ph, 0.0, b)),
    ("только SPA", lambda d, ph, ps, b: T.verdict(d, 0.0, ps, b)),
    ("знак перевёрнут", lambda d, ph, ps, b: T.verdict(-d, ph, ps, b)),
    ("лучше при Δ = 0", lambda d, ph, ps, b: T.verdict(-1e-300 if d == 0.0 else d, ph, ps, b)),
    ("слова лучше/хуже", lambda d, ph, ps, b: T.verdict(d, ph, ps, b).replace("не лучше", "лучше")),
    ("эквивалентно", lambda d, ph, ps, b: T.verdict(d, ph, ps, b) + "; эквивалентно"),
])
def test_mut_verdict_is_caught(name, fn):     # IV-M15
    assert verdict_problems(fn) != []


def test_verdict_texts_follow_spec_7_4():
    assert T.verdict(-0.2, 0.2, 0.01, "S-IVC").startswith("численно лучше S-IVC; не подтверждено")
    assert T.verdict(-0.2, 0.01, 0.01, "S-IVC").startswith("лучше S-IVC; подтверждено")
    assert T.verdict(0.2, 0.001, 0.001, "S-IVP").startswith("численно не лучше S-IVP; не подтверждено")


def ckpt(tmp_path, **keys):
    p = tmp_path / "CHECKPOINT.json"
    p.write_text(json.dumps(keys, indent=1, sort_keys=True), encoding="utf-8")
    return p


def test_load_inputs_refuses_without_own_key_without_series_or_not_admitted(tmp_path):
    with pytest.raises(SystemExit, match="оценка отказана"):
        C.load_inputs(ckpt(tmp_path, **{"S.Z.registered": dict(n=900, n_wide=3500, n_base=890)}), tmp_path / "IV")     # чужой ключ не годится
    own = {"S.IV.registered": dict(n=873, n_wide=3451, n_base=868)}
    with pytest.raises(SystemExit, match="нет рядов IV"):
        C.load_inputs(ckpt(tmp_path, **own), tmp_path / "IV")
    (tmp_path / "IV").mkdir()
    for v in C.IVF.values():
        (tmp_path / "IV" / (v + ".parquet")).write_bytes(b"x")
    with pytest.raises(SystemExit, match="допуск не пройден"):
        C.load_inputs(ckpt(tmp_path, **{"S.IV.registered": dict(n=868, n_wide=3441, n_base=868)}), tmp_path / "IV")


def fake_world(tmp_path, monkeypatch, n=40, tweak=None):
    d = pd.bdate_range("2018-01-02", periods=n)
    tp = d.shift(1)
    rv = np.exp(np.random.default_rng(1).normal(size=n))
    F0 = rv * 1.1
    pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=F0, pi=0.5)).to_parquet(tmp_path / "rck.parquet")
    pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=F0)).to_parquet(tmp_path / "rcd.parquet")
    (tmp_path / "IV").mkdir()
    for k, v in C.IVF.items():
        a = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, lnr=np.zeros(n)))
        if tweak and tweak[0] == k:
            a = tweak[1](a)
        a.to_parquet(tmp_path / "IV" / (v + ".parquet"))
    x = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, K1=F0, K2=F0, K3=F0, F=F0, W5G=F0))
    monkeypatch.setattr(C.K, "load", lambda: x)
    monkeypatch.setattr(C, "RCK", tmp_path / "rck.parquet")
    monkeypatch.setattr(C, "OTHER", {"S-RCK": tmp_path / "rck.parquet", "S-RCD": tmp_path / "rcd.parquet"})
    monkeypatch.setattr(C, "N_D", n)
    monkeypatch.setattr(C, "FIRST", str(tp.min().date()))
    monkeypatch.setattr(C, "LAST", str(tp.max().date()))
    return ckpt(tmp_path, **{"S.IV.registered": dict(n=873, n_wide=3451, n_base=868)}), d, tp


def test_load_inputs_honest_gives_same_dates_as_rck_and_n_from_own_key(tmp_path, monkeypatch):
    cp, d, tp = fake_world(tmp_path, monkeypatch)
    inp = C.load_inputs(cp, tmp_path / "IV")
    assert (inp["N"], inp["N_wide"]) == (873, 3451) and inp["d"].equals(pd.DatetimeIndex(d)) and inp["tp"].equals(pd.DatetimeIndex(tp))
    assert set(inp["F"]) >= set(C.SHOWN) and all(len(v) == 40 for v in inp["F"].values())


@pytest.mark.parametrize("name,tw", [
    ("t_plus сдвинут на +1 день", lambda a: a.assign(t_plus=a["t_plus"] + pd.Timedelta(days=1))),
    ("d сдвинут на +1 день", lambda a: a.assign(d=a["d"] + pd.Timedelta(days=1))),
    ("rv подменён", lambda a: a.assign(rv=a["rv"] * (1 + 1e-12))),
    ("выброшена строка", lambda a: a.iloc[:-1]),
    ("F ≤ 0", lambda a: a.assign(lnr=-np.inf)),
    ("F нечисловой", lambda a: a.assign(lnr=np.nan)),
])
def test_load_inputs_refuses_date_set_rv_and_bad_forecast(tmp_path, monkeypatch, name, tw):
    cp, d, tp = fake_world(tmp_path, monkeypatch, tweak=("S-IVL", tw))
    with pytest.raises(SystemExit):
        C.load_inputs(cp, tmp_path / "IV")
