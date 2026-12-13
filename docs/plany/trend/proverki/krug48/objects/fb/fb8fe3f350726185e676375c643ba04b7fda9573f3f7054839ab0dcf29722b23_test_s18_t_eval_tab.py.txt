"""S-T-EVAL (Ж-262, Ж-263; `S_T_SPEC.md` разд. 9.1, 9.3, 9.4, 9.6), тестировщик: `t_eval_cfg`, `t_eval_tab` — константы, N своей регистрации (№ 178), известные ответы QLIKE и Δ (знак, база S-RCK и А1), Холм m = 7 (№ 103),
формулировки (№ 125 / 158), загрузка рядов (множество дат = rck.parquet). Синтетика (2198 дат, B = 200); независимые формулы — здесь. Боевые выходы не пишутся; мутант = подмена функции, оракул обязан падать."""
import json

import numpy as np
import pandas as pd
import pytest

import test_s18_t_eval_fx as FX
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import t_eval_cfg as C
from models_v2.s18 import t_eval_tab as T

HYP = ["S-RCKT|S-RCK", "S-RCKT|S-RCKTp", "S-RCKT|W5-G", "X1_T(S-RCKT)|X1", "S-RCKT|S-RCD", "S-RCKT|K2", "S-RCKT|K3"]


def caught(oracle, *a) -> bool:
    try:
        oracle(*a)
    except AssertionError:
        return True
    return False


def holm(p, N):
    o, out, run = np.argsort(p, kind="stable"), np.zeros(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (N - r) * p[i]))
        out[i] = run
    return out


@pytest.fixture(scope="module")
def built():
    with pytest.MonkeyPatch.context() as mp:
        FX.patch_boot(mp)
        rv, tp, d, F = FX.world()
        ls = T.losses(rv, F)
        spa = T.spa_blocks(ls)
        yield dict(rv=rv, tp=tp, d=d, F=F, ls=ls, spa=spa, tb=T.table(rv, tp, F, ls), st=T.stats(tp, ls, spa, 868, 3441, np.asarray(d >= pd.Timestamp(C.ACTIVE_FROM))))
    S.idx_for.cache_clear()


def test_spec_constants_and_families():
    assert (C.THR, C.KTRIM, C.N_HOLM, C.N_WIDE, C.M_FAMILY, C.N_D, C.ACTIVE_FROM, C.KEY) == ({"У1-S": 0.415, "У2-S": 0.50, "У3-S": 1.00}, 22, 868, 3441, 7, 2198, "2020-08-03", "S.T.eval")
    assert (S.B, S.MEAN_BLOCK, S.SEED, S.nw_lag(C.N_D)) == (10000, 20, 0, 8) and (C.FIRST, C.LAST) == ("2018-01-04", "2026-11-10")
    assert len(C.MCS_SET) == 14 and set(C.MCS_SET) == {"S-RCKT", "S-RCKTp", "S-RCKTs", "S-RCKT0", "S-RCDT", "S-RCK", "S-RCD", "S-RCKZ", "S-RL1", "W5-G", "X1", "K2", "K3", "B_mix"}
    assert ["%s|%s" % hb for hb in T.FAM] == HYP and len(T.FAM) == C.M_FAMILY
    assert T.SPA_BLOCKS["a"] == ("S-RCK", ("S-RCKT",)) and T.SPA_BLOCKS["b"] == ("S-RCKTp", ("S-RCKT",)) and T.SPA_BLOCKS["c"][0] == "S-RCK" and len(T.SPA_BLOCKS["c"][1]) == 5 and T.SPA_BLOCKS["d"][0] == "X1" and len(T.SPA_BLOCKS["d"][1]) == 5
    assert T.SPA_OF == {("S-RCKT", "S-RCK"): "a", ("S-RCKT", "S-RCKTp"): "b", ("X1_T(S-RCKT)", "X1"): "d"}


def ckpt(tmp_path, own=None, c0=True, later=True):
    cp = {"S.RCD.registered": dict(n=900, n_wide=3500)} if later else {}
    if own is not None:
        cp["S.T.registered"] = dict(own, c0=c0)
    p = tmp_path / "CHECKPOINT.json"
    p.write_text(json.dumps(cp), encoding="utf-8")
    return p


def test_registered_n_is_own_key_not_maximum_over_all_keys_n178(tmp_path):
    p = ckpt(tmp_path, dict(n=868, n_wide=3441))
    assert C.registered_n(p) == (868, 3441)      # позднейшая S.RCD.registered (900 / 3500) не влияет
    assert C.registered_n(ckpt(tmp_path, dict(n=863, n_wide=3431))) == (863, 3431)
    mx = lambda c: max((v["n"], v["n_wide"]) for k, v in json.loads(c.read_text(encoding="utf-8")).items() if k.endswith(".registered"))
    assert mx(p) == (900, 3500) and C.registered_n(p) != mx(p)      # мутант «максимум по всем S.*.registered» дал бы 900 / 3500 (№ 178, T-M10)


def test_registered_n_refuses_without_key_without_n_wide_and_when_c0_false(tmp_path):
    for p in (ckpt(tmp_path, None), ckpt(tmp_path, dict(n=868)), ckpt(tmp_path, dict(n=868, n_wide=3441), c0=False)):
        with pytest.raises(SystemExit):
            C.registered_n(p)


def oracle_table(tb, rv, F):
    assert list(tb["series"][:len(C.SHOWN)]) == list(C.SHOWN)
    for _, r in tb.iterrows():
        q = FX.ql(rv, F[r["series"]]).mean()
        assert abs(r["qlike"] / q - 1) < 1e-12 and r["n"] == C.N_D and r["first_tplus"] == C.FIRST and r["last_tplus"] == C.LAST
        for b in C.BASES:
            assert abs(r["d_%s_pct" % b] - 100 * (q - FX.ql(rv, F[b]).mean()) / FX.ql(rv, F[b]).mean()) < 1e-9


def test_table_known_answers_all_dates_sign_and_base(built):
    oracle_table(built["tb"], built["rv"], built["F"])
    r = built["tb"].set_index("series")
    q = lambda k: FX.ql(built["rv"], built["F"][k]).mean()
    assert abs(r.at["S-RCKT", "d_S-RCK_pct"] - 100 * (q("S-RCKT") - q("S-RCK")) / q("S-RCK")) < 1e-9      # база S-RCK
    assert abs(r.at["S-RCKT", "d_S-RCKTp_pct"] - 100 * (q("S-RCKT") - q("S-RCKTp")) / q("S-RCKTp")) < 1e-9   # база А1 = S-RCKTp
    assert r.at["S-RCKT", "d_S-RCK_pct"] < 0 and r.at["S-RCK", "d_S-RCK_pct"] == 0.0 and r.at["S-RCKT", "d_S-RCK_pct"] != r.at["S-RCKT", "d_S-RCKTp_pct"]


def test_table_mutants_sign_base_trim_and_mean_of_annual_are_caught(built):
    tb, rv, F, tp = built["tb"], built["rv"], built["F"], built["tp"]
    t2 = tb.copy()
    t2["d_S-RCK_pct"] = -t2["d_S-RCK_pct"]
    assert caught(oracle_table, t2, rv, F)
    t3 = tb.copy()
    t3["d_S-RCK_pct"] = t3["d_S-RCKTp_pct"]                                          # база не S-RCK
    assert caught(oracle_table, t3, rv, F)
    y = tp.year.to_numpy()
    t4 = tb.copy()
    t4["qlike"] = [float(np.mean([FX.ql(rv, F[s])[y == g].mean() for g in np.unique(y)])) for s in t4["series"]]      # № 160
    assert caught(oracle_table, t4, rv, F)
    t5 = tb.copy()
    t5["n"] = C.N_D - 44                                                              # обрезка дат
    assert caught(oracle_table, t5, rv, F)


def test_stats_family_holm_n_868_3441_m7_known_answer_and_mutations_n103(built):
    st = built["st"]
    m = st[st["kind"] == "main"]
    assert list(m["hypothesis"]) == HYP and (m["n_holm"] == 868).all() and (m["n_holm_wide"] == 3441).all() and (m["m_family"] == 7).all()
    p = m["p_dm"].to_numpy()
    for col, N in (("p_holm_N", 868), ("p_holm_Nwide", 3441), ("p_holm_m", 7)):
        assert np.allclose(m[col], holm(p, N), rtol=1e-12, atol=0), col
    assert not np.allclose(m["p_holm_N"], holm(p, len(p)), rtol=1e-9, atol=0) and not np.allclose(m["p_holm_N"], holm(p, 900), rtol=1e-9, atol=0)       # N = числу строк / максимум по ключам


def test_mut_holm_n_equals_rows_changes_verdict_and_is_caught(built):
    tp, ls = built["tp"], built["ls"]
    act = np.asarray(built["d"] >= pd.Timestamp(C.ACTIVE_FROM))
    st7 = T.stats(tp, ls, built["spa"], 7, 7, act)      # мутант: N = числу гипотез
    st = built["st"]
    a, b = st[st["kind"] == "main"], st7[st7["kind"] == "main"]
    assert not np.allclose(a["p_holm_N"], b["p_holm_N"], rtol=1e-9, atol=0) and (b["p_holm_N"] <= a["p_holm_N"] + 1e-15).all()
    with pytest.raises(ValueError):
        T.stats(tp, ls, built["spa"], 3, 3, act)


def test_stats_verdict_words_match_rules_n125_n158(built):
    m = built["st"][built["st"]["kind"] == "main"]
    for _, r in m.iterrows():
        conf = r["delta_pct"] < 0 and r["p_holm_N"] < 0.05 and r["p_spa_c"] < 0.05
        assert r["verdict"].startswith("лучше") == bool(conf)
        assert ("численно не лучше" in r["verdict"]) == (r["delta_pct"] >= 0) and "эквивал" not in r["verdict"]
        assert (r["delta_pct"] < 0) or not r["verdict"].startswith("лучше")
    assert (built["st"][built["st"]["kind"] != "main"]["verdict"].str.contains("справочно")).all()


@pytest.mark.parametrize("delta,ph,ps,want", [(-0.1, 0.01, 0.01, "лучше B; подтверждено"), (-0.1, 0.05, 0.01, "численно лучше B; не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)"),
                                              (-0.1, 0.01, 0.05, "численно лучше B; не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)"), (0.0, 0.0, 0.0, "численно не лучше B; не подтверждено"),
                                              (0.2, 0.001, 0.001, "численно не лучше B; не подтверждено"), (-0.1, 0.049999, 0.049999, "лучше B; подтверждено")])
def test_verdict_known_answers(delta, ph, ps, want):
    v = T.verdict(delta, ph, ps, "B")
    assert v.startswith(want.split(" (")[0]) and "эквивал" not in v and (v.startswith("лучше") == want.startswith("лучше"))
    if want.startswith("численно"):
        assert v.startswith(want)


def test_mut_verdict_confirmed_without_spa_or_flipped_sign_is_caught():
    mut_a = lambda d, ph, ps, b: ("лучше %s; подтверждено" % b) if (d < 0 and ph < 0.05) else "численно не лучше %s; не подтверждено" % b      # без p SPA
    mut_b = lambda d, ph, ps, b: T.verdict(-d, ph, ps, b)                                                                                        # знак Δ перевёрнут
    def oracle(fn):
        assert fn(-0.1, 0.01, 0.2, "B").startswith("численно лучше")
        assert fn(0.1, 0.01, 0.01, "B").startswith("численно не лучше")
    oracle(T.verdict)
    assert caught(oracle, mut_a) and caught(oracle, mut_b)


# ───────── множество дат = rck.parquet (E.G1): загрузка рядов ─────────
@pytest.fixture
def frames_env(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    tp, d = FX.calendar()
    n = len(tp)
    base = pd.DataFrame(dict(d=d, t_plus=tp, rv=np.exp(rng.normal(0, 0.5, n)), cfg8=np.exp(rng.normal(0, 0.1, n)), F=np.exp(rng.normal(0, 0.2, n)), X1_R=np.exp(rng.normal(0, 0.2, n))))
    paths = {}
    for k, (_, fc, lc) in C.SERIES.items():
        paths[k] = (tmp_path / (k + ".parquet"), fc, lc)
        base.to_parquet(paths[k][0])
    monkeypatch.setattr(C, "SERIES", paths)
    return base, pd.DataFrame(dict(C=base["cfg8"].to_numpy())), paths


def test_frames_accepts_equal_dates_and_refuses_shifted_dates_cfg8_and_nan(frames_env):
    base, x, paths = frames_env
    assert set(C._frames(x, base)) == set(C.SERIES)
    bad = base.assign(t_plus=base["t_plus"] + pd.Timedelta(days=1))
    bad.to_parquet(paths["S-RCKT"][0])                                      # t⁺ сдвинут на день — множество дат ≠ rck.parquet
    with pytest.raises(SystemExit):
        C._frames(x, base)
    base.to_parquet(paths["S-RCKT"][0])
    base.assign(cfg8=base["cfg8"] * 1.001).to_parquet(paths["S-RCKTp"][0])
    with pytest.raises(SystemExit):
        C._frames(x, base)
    base.to_parquet(paths["S-RCKTp"][0])
    base.assign(F=np.where(np.arange(len(base)) == 5, np.nan, base["F"])).to_parquet(paths["S-RCDT"][0])
    with pytest.raises(SystemExit):
        C._frames(x, base)
    base.to_parquet(paths["S-RCDT"][0])
    base.assign(rv=base["rv"] * (1 + 1e-9)).to_parquet(paths["S-RCKT0"][0])      # rv не побитно
    with pytest.raises(SystemExit):
        C._frames(x, base)
    base.iloc[:-1].to_parquet(paths["S-RCKTs"][0])                           # 2197 дат
    base.to_parquet(paths["S-RCKT0"][0])
    with pytest.raises(SystemExit):
        C._frames(x, base)
