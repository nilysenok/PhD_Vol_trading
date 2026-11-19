"""W15-BD, тестировщик: проход `wbd_walk` — независимое решение месяца (`s18_wbd_helpers.oracle_F`), PIT, вложение в W9, уровень, обмен K2 ↔ K3, и мутанты (копии в tmp_path).
Миры: нуль 85200, эффект 85202 (синтетика над W9; реальная RV заменена NaN сразу, потерь на реальной RV нет), порча будущего 85201.
Мутант, ломающий проход исключением (ValueError и т. п.), считается пойманным: честный код проходит без исключений."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s18_wbd_helpers as H
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import wbd_data as BD
from models_v2.s18 import wbd_syn as SY
from models_v2.s18 import wbd_walk as WW0
from models_v2.s18 import wk_syn as KS

guard = H.guard
CAUGHT = H.CAUGHT + (ValueError, np.linalg.LinAlgError, FloatingPointError, IndexError, KeyError)
VARS = ("bd1", "bdl", "bda", "bdx")
_C: dict = {}


def D_of(W):
    """Кадр и мир эффекта для модуля прохода W (если W.BD подменён — кадр строится его `load`)."""
    if W.BD is BD:
        return H.world("eff", H.SEED_EFF)
    D = W.BD.load()
    nan = np.full(len(D["F0"]), np.nan)
    D = KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), nan)
    return KS.with_rv(D, SY.eff(D, H.SEED_EFF))


def Fv(W, D, var, pool=None):
    return W.assemble(D, var, W.walk(D, var, pool))["F"].to_numpy()


def act_months(D):
    pos = YA.month_starts(D["x"]["d"])
    return [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= 630]


# ---------------------------------------------------------------- честные проверки (принимают модуль W)
def a_oracle(W, tmp):
    D = D_of(W)
    for v in VARS:
        F, G = Fv(W, D, v), H.oracle_F(D, v)
        err = float(np.max(np.abs(np.log(F / G))))
        assert err < 1e-9, "%s: F ≠ независимому решению месяца (max |Δ ln F| = %.2e)" % (v, err)
        assert not np.array_equal(F, D["F0"]), "%s: F совпал с W9 везде (тест слеп)" % v


def _corrupt(Ds, i, rng):
    ds = Ds["d"][i]
    C = H.copy_world(Ds)
    ft, fd = Ds["tp"] > ds, Ds["d"] > ds
    C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
    C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
    C["c"][fd] += rng.normal(0, 0.2, fd.sum())
    for z in C["Z"].values():
        z[fd] += rng.normal(0, 2.0, z[fd].shape)
    return C


def a_pit(W, tmp):
    D = D_of(W)
    act = act_months(D)
    rng = np.random.default_rng(H.SEED_PIT)
    base = {v: Fv(W, D, v) for v in VARS}
    for i in (act[12] + 5, act[50] + 3):
        C = _corrupt(D, i, rng)
        for v in VARS:
            assert Fv(W, C, v)[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча будущего после %s меняет F ≤ d*" % (v, pd.Timestamp(D["d"][i]).date())


def a_pool_guard(W, tmp):
    D = D_of(W)
    a = act_months(D)[3]
    leak = lambda m: np.append(RL.pool_of("CK", None, D["x"], m), m)  # noqa: E731
    H.expect_refuse(lambda: W.walk(D, "bd1", leak), "пул с парой t⁺ > D («закрыто + 1»)")


def a_chan(W, tmp):
    D = D_of(W)
    c = D["c"]
    for v in VARS + ("bdg",):
        assert np.abs(W.chan(D, v)).tobytes() == np.abs(c).tobytes(), "%s: обмен изменил |d|" % v
    sg = H.my_flip(D["d"])
    assert W.chan(D, "bdx").tobytes() == (sg * c).tobytes() and (sg < 0).any() and (sg > 0).any(), "BDx: знак не по чётности 12·год + месяц"
    assert W.chan(D, "bdg").tobytes() == (-c).tobytes() and W.chan(D, "bd1").tobytes() == c.tobytes(), "bdg / bd1"


def a_nest(W, tmp):
    D = D_of(W)
    empty = lambda a: np.array([], int)  # noqa: E731
    for v in VARS:
        assert Fv(W, D, v, empty).tobytes() == D["F0"].tobytes(), "%s: пустой пул — F ≠ W9" % v
    old = W.LAM
    W.LAM = np.array([0.0, 1e300])
    try:
        for v in W.NORM:
            assert Fv(W, D, v).tobytes() == D["F0"].tobytes(), "%s: λ_L → ∞ — F ≠ W9 побитно" % v
    finally:
        W.LAM = old
    D1 = KS.with_rv(D, D["F0"].copy())
    assert Fv(W, D1, "bdl").tobytes() == D["F0"].tobytes(), "BDl: RV ≡ W9 — F ≠ W9"


def a_swap(W, tmp):
    D = D_of(W)
    f1, fg, fx = Fv(W, D, "bd1"), Fv(W, D, "bdg"), Fv(W, D, "bdx")
    assert float(np.max(np.abs(np.log(fg / f1)))) <= 1e-12, "глобальный обмен ≠ BD1 (лемма DIFF разд. 6)"
    assert float(np.max(np.abs(np.log(fx / f1)))) > 1e-6, "частичный обмен BDx = BD1"


def a_rvnan(W, tmp):
    D = W.syn_frame()
    assert np.isnan(D["rv"]).all() and D["x"]["rv"].isna().all(), "rv кадра синтетики не NaN"


def a_property(W, tmp):
    D = D_of(W)
    for v in W.NORM:
        parts = W.walk(D, v)
        for a, _, r in parts:
            if r["active"]:
                assert abs(r["lev"]["dA_T"]) <= 1e-12 and r["lev"]["nclip_T"] == 0, "%s: mean_T A ≠ 1 после обрезки" % v


HONEST = [a_oracle, a_pit, a_pool_guard, a_chan, a_nest, a_swap, a_rvnan, a_property]
_P = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
_G = 'if len(P) and D["tp"][P].max() > D["d"][a]:'
_FIN = "lnA[okR], m, nclip = SM.final(hT, hR)"
MUT = {
    "TW-m01_zakryto_plus1_bez_storozha": ([(_P, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))'), (_G, "if False:")], a_oracle),
    "TW-m02_zakryto_plus1_storozh_otkazyvaet": ([(_P, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')], a_oracle),
    "TW-m03_storozh_pula_snyat": ([(_G, "if False:")], a_pool_guard),
    "TW-m04_ehat_po_stokam_za_mesyac": ([('rows = np.flatnonzero(~D["mask_bd"][:a])', 'rows = np.flatnonzero(~D["mask_bd"][:a + 40])')], a_pit),
    "TW-m05_ehat_po_vsej_vyborke": ([('rows = np.flatnonzero(~D["mask_bd"][:a])', 'rows = np.flatnonzero(~D["mask_bd"])')], a_pit),
    "TW-m06_ostatok_pula_ot_ehat_chuzhogo_mesyaca": ([('u, gam, res["nS"], res["r2e"] = ehat(D, c, a, Q)', 'u, gam, res["nS"], res["r2e"] = ehat(D, c, a, Q)\n        u[: len(T)] = ehat(D, c, max(a - 21, 8), T)[0]')], a_oracle),
    "TW-m07_standartizaciya_po_T_i_R": ([("XT, XR = M.std(u[: len(T), None], u[len(T):, None])", "XT, XR = M.std(u[:, None], u[len(T):, None])\n    XT = XT[: len(T)]")], a_oracle),
    "TW-m08_shtraf_na_svobodnom_chlene": ([("LAM = np.array([0.0, QM.LAM_L])", "LAM = np.array([QM.LAM_L, QM.LAM_L])")], a_oracle),
    "TW-m09_kT_primenen_k_BD1": ([(_FIN, "lnA[okR], m, nclip = M.calibrate(hT, U[T], hR)")], a_oracle),
    "TW-m10_normirovka_a_clip_h_minus_mean": ([(_FIN, "hc = hT.mean()\n    lnA[okR], m, nclip = np.clip(hR - hc, (hT - hc).min(), (hT - hc).max()), hc, 0")], a_oracle),
    "TW-m11_bez_obrezki": ([(_FIN, "lnA[okR], m, nclip = hR - SM.lme(hT), SM.lme(hT), 0")], a_oracle),
    "TW-m12_globalnyj_obmen_vmesto_chastichnogo": ([('else BD.flip_months(D) * D["c"]', 'else -D["c"]')], a_oracle),
    "TW-m13_obmen_menyaet_modul_d": ([('else BD.flip_months(D) * D["c"]', 'else np.where(BD.flip_months(D) < 0, -0.9 * D["c"], D["c"])')], a_chan),
    "TW-m14_luchshij_kanal_dnya_v_vypuske": ([("F = np.where(done, F0 * np.exp(lnA), F0)",
                                               'rv_ = x["rv"].to_numpy()[:n]\n    F = np.where(done, np.where(np.abs(np.log(D["K2"][:n] / rv_)) < np.abs(np.log(D["K3"][:n] / rv_)), D["K2"][:n], D["K3"][:n]), F0)')], a_oracle),
    "TW-m15_rv_kadra_ne_NaN": ([('return KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), nan)', "return KS.with_rv(D, nan)")], a_rvnan),
    "TW-m16_rv_polya_ne_NaN": ([('return KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), nan)', 'return KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), D["rv"])')], a_rvnan),
    "TW-m17_T_s_maskoj": ([("T = P[~mask[P]]", "T = P")], a_oracle),
    "TW-m18_aktivnost_s_pervogo_mesyaca": ([("active=len(P) >= RW.MIN_POOL", "active=len(P) >= 1")], a_oracle),
    "TW-m21_shtraf_ogranichen_sverhu_nejtralnaya_tochka": ([("th = QM.fit_ln(XT, np.log(U[T]), LAM)", "th = QM.fit_ln(XT, np.log(U[T]), np.minimum(LAM, 1.0))")], a_nest),
    "TW-m22_BDl_s_sdvigom_urovnya": ([("return dict(res, k=k, nclip=nclip, lnA=lnA, sha=WK._sha(T, U[T]))", "return dict(res, k=k, nclip=nclip, lnA=lnA + 1e-6, sha=WK._sha(T, U[T]))")], a_nest),
    "TW-m23_pustoj_pul_aktiven": ([("active=len(P) >= RW.MIN_POOL", "active=True")], a_nest),
    "TW-m19_BDl_uroven_po_T_i_R": ([("lnA[okR], k, nclip = M.calibrate(np.zeros(len(T)), U[T], np.zeros(int(okR.sum())))",
                                     "lnA[okR], k, nclip = M.calibrate(np.zeros(len(T) + int(okR.sum())), np.r_[U[T], U[R[okR]]], np.zeros(int(okR.sum())))")], a_oracle),
}
DATA_MUT = {
    "TD-m01_lag_nulevoj": ([("S[1:, 0] = c[:-1]", "S[:, 0] = c")], a_oracle),
    "TD-m02_srednee_lagov_s_tekushchim": ([("S[NLAG:, 1] = (cs[i] - cs[i - NLAG]) / NLAG", "S[NLAG:, 1] = (cs[i + 1] - cs[i + 1 - NLAG]) / NLAG")], a_oracle),
    "TD-m03_z_budushchego_dnya": ([('S[:, 2:] = D["Z"]["main"]', 'zf = np.vstack([D["Z"]["main"][1:], D["Z"]["main"][-1:]])\n    S[:, 2:] = np.where(np.isfinite(zf), zf, D["Z"]["main"])')], a_pit),
    "TD-m05_obmen_vezde": ([("return np.where((12 * di.year + di.month) % 2 == 1, -1.0, 1.0)", "return -np.ones(len(di))")], a_oracle),
    "TD-m06_maska_bez_pervyh_5": ([("mb[:NLAG] = True", "mb[:NLAG - 1] = True")], a_oracle),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_walk(tmp_path, c):
    c(WW0, tmp_path)


def test_control_copy_clean(tmp_path):
    W = H.mutant(tmp_path, "wbd_walk", [], "ctl")
    for c in HONEST:
        c(W, tmp_path)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_walk_mutant_caught(tmp_path, k):
    pairs, check = MUT[k]
    W = H.mutant(tmp_path, "wbd_walk", pairs)
    with pytest.raises(CAUGHT):
        check(W, tmp_path)


@pytest.mark.parametrize("k", list(DATA_MUT), ids=list(DATA_MUT))
def test_data_mutant_through_walk_caught(tmp_path, k):
    pairs, check = DATA_MUT[k]
    Dm = H.mutant(tmp_path, "wbd_data", pairs)
    W = H.mutant(tmp_path, "wbd_walk", [])
    W.BD = Dm
    with pytest.raises(CAUGHT):
        check(W, tmp_path)


def test_parity_direction_is_equivalent_by_lemma(monkeypatch):
    """Эквивалентный мутант: чётность обмена «наоборот» (σ → −σ) даёт тот же F у BDx — это глобальный обмен поверх частичного (лемма DIFF разд. 6),
    поэтому тест чётности не может его отличить; фиксируем как свойство, а не как пойманный мутант."""
    D = H.world("eff", H.SEED_EFF)
    f = Fv(WW0, D, "bdx")
    monkeypatch.setattr(BD, "flip_months", lambda D_: -H.my_flip(D_["d"]))
    assert float(np.max(np.abs(np.log(Fv(WW0, D, "bdx") / f)))) <= 1e-12, "σ → −σ меняет BDx (лемма нарушена)"


def test_pit_check_is_not_blind():
    """Порча пары пула, W9 пары и строки S_D меняет BD1 месяца (тест PIT не слеп)."""
    D = H.world("eff", H.SEED_EFF)
    act = act_months(D)
    i = act[40] + 4
    a = max(p for p in YA.month_starts(D["x"]["d"]) if p <= i)
    P = RL.pool_of("CK", None, D["x"], a)
    j = int(P[np.argmax(D["tp"][P])])
    base = Fv(WW0, D, "bd1")
    for what, key, row in (("RV пары пула", "rv", j), ("W9 пары пула", "F0", j), ("d строки S_D", "c", a - 1)):
        C = H.copy_world(D)
        C[key][row] = C[key][row] * 50.0 if key != "c" else C[key][row] + 0.5
        assert Fv(WW0, C, "bd1")[a:i + 1].tobytes() != base[a:i + 1].tobytes(), "порча «%s» не меняет BD1 (проверка PIT слепа)" % what


def test_null_world_cost_small_and_effect_world_gains():
    """Известный ответ: в нуле цена шума BD1 к W9 мала, в мире эффекта BD1 лучше W9, а контроли (BDx, BDa, BDl) эффекта не берут."""
    Dn, De = H.world("null", H.SEED_NULL), H.world("eff", H.SEED_EFF)
    a = (np.arange(len(Dn["d"])) >= act_months(Dn)[0]) & ~H.my_mask(Dn)
    q = lambda D, F: KS.qlike(D["rv"][a], F[a])  # noqa: E731
    cost = 100 * (q(Dn, Fv(WW0, Dn, "bd1")) / q(Dn, Dn["F0"]) - 1)
    assert cost <= 0.5, "цена шума BD1 в нуле %.3f %% > 0,50 %%" % cost
    g = {v: 100 * (q(De, Fv(WW0, De, v)) / q(De, De["F0"]) - 1) for v in VARS}
    assert g["bd1"] < -1.0, "BD1 не берёт эффект направления: %s" % g
    assert all(g[v] > -0.5 for v in ("bdl", "bda", "bdx")), "контроль берёт эффект: %s" % g


# ---------------------------------------------------------------- запись, отказ до записи (№ 174), --check только читает (№ 123)
class Run:
    def __init__(self, W, mp, tmp, reg_ok=True):
        self.W, self.tmp = W, tmp
        D0 = H.world("null", H.SEED_NULL)
        self.D = dict(D0, x=D0["x"].assign(rv=D0["rv"]))       # синтетическая RV и в кадре x (сборка читает x["rv"])
        self.loaded = []
        self.out = tmp / "out"
        rck = pd.DataFrame({"d": self.D["x"]["d"].to_numpy(), "t_plus": self.D["x"]["t_plus"].to_numpy(), "rv": self.D["rv"]})
        rck.to_parquet(tmp / "rck.parquet")
        mp.setattr(W, "OUT", self.out)
        mp.setattr(W.WFD, "RCK", tmp / "rck.parquet")
        mp.setattr(W.BD, "load", lambda: self.loaded.append(1) or self.D)
        if reg_ok:
            mp.setattr(W.REG, "require", lambda team, cfg: None)

        def deny(team, cfg):
            raise SystemExit("нет в реестре")
        if not reg_ok:
            mp.setattr(W.REG, "require", deny)

    def files(self):
        return sorted(str(p.relative_to(self.out)) for p in self.out.rglob("*")) if self.out.exists() else []


def r_refuse_before_read(W, mp, tmp):
    r = Run(W, mp, tmp, reg_ok=False)
    H.expect_refuse(lambda: W.run("bd1"), "run без регистрации")
    assert not r.loaded and r.files() == [], "данные читались / файлы записаны до отказа регистрации (№ 174)"


def r_repeat(W, mp, tmp):
    r = Run(W, mp, tmp)
    r.out.mkdir()
    (r.out / "W15-BD1.parquet").write_text("x")
    H.expect_refuse(lambda: W.run("bd1"), "повторная запись")
    assert not r.loaded and (r.out / "W15-BD1.parquet").read_text() == "x", "перезапись при повторе"


def r_not_rck(W, mp, tmp):
    r = Run(W, mp, tmp)
    rv = r.D["rv"].copy()
    rv[10] *= 2
    pd.DataFrame({"d": r.D["x"]["d"].to_numpy(), "t_plus": r.D["x"]["t_plus"].to_numpy(), "rv": rv}).to_parquet(tmp / "rck.parquet")
    H.expect_refuse(lambda: W.run("bd1"), "rv ≠ rck")
    assert r.files() == [], "запись до отказа: %s" % r.files()


def r_write(W, mp, tmp):
    r = Run(W, mp, tmp)
    df = W.run("bdx")
    f = r.out / "W15-BDx.parquet"
    assert r.files() == ["W15-BDx.parquet", "_part"] and f.exists(), "состав записи: %s" % r.files()
    assert float(np.max(np.abs(np.log(pd.read_parquet(f)["F"].to_numpy() / H.oracle_F(r.D, "bdx"))))) < 1e-9, "записанный F ≠ независимому решению"
    assert len(df) == W.WFD.N_D and np.isfinite(df["F"]).all()
    H.expect_refuse(lambda: W.run("bdx"), "повтор после записи")
    H.expect_refuse(lambda: W.run("bdg"), "запись варианта проверки bdg")


def r_check_readonly(W, mp, tmp):
    Run(W, mp, tmp)                      # OUT → tmp/out (не создан): ряды «не записаны»
    mp.setattr(W, "syn_frame", lambda: H.frame())
    assert W.check() == [], "честная проверка на синтетике отказала"
    assert not (tmp / "out").exists(), "--check создал выходной каталог (№ 123)"


def r_check_tamper(W, mp, tmp):
    r = Run(W, mp, tmp)
    for v in W.VARS:
        W.run(v)
    assert W.check() == [], "честная сверка записанного отказала"
    f = r.out / "W15-BDa.parquet"
    df = pd.read_parquet(f)
    df.loc[1000, "F"] *= 1 + 1e-9
    df.to_parquet(f)
    assert W.check(), "подмена записанного ряда не замечена --check"


RUN = [r_refuse_before_read, r_repeat, r_not_rck, r_write, r_check_readonly, r_check_tamper]
RUN_MUT = {
    "TR-m01_bez_proverki_reestra": ([('REG.require("BD", VARS[var]["id"])', "pass")], r_refuse_before_read),
    "TR-m02_povtor_razreshyon": ([("if f.exists():\n        raise", "if False:\n        raise")], r_repeat),
    "TR-m03_bez_sverki_s_rck": ([("if len(df) != WFD.N_D or not all(", "if False and not all(")], r_not_rck),
    "TR-m04_zapis_do_otkaza": ([("    ref = pd.read_parquet(WFD.RCK", '    (OUT / "_part").mkdir(parents=True, exist_ok=True)\n    df.to_parquet(OUT / "x.parquet")\n    ref = pd.read_parquet(WFD.RCK')], r_not_rck),
    "TR-m05_proverka_pishet": ([("    bad = []\n    saved =", '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "leak.txt").write_text("x")\n    bad = []\n    saved =')], r_check_readonly),
    "TR-m06_sverka_zapisannogo_otklyuchena": ([('bad += [] if same else ["%s: записанный ряд ≠ повторный walk" % VARS[v]["id"]]', "pass")], r_check_tamper),
    "TR-m07_zapis_varianta_proverki": ([("if var not in VARS:", "if var not in VARS and var not in CHK:")], r_write),
}


@pytest.mark.parametrize("c", RUN, ids=lambda f: f.__name__)
def test_honest_run(tmp_path, monkeypatch, c):
    c(WW0, monkeypatch, tmp_path)


@pytest.mark.parametrize("k", list(RUN_MUT), ids=list(RUN_MUT))
def test_run_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = RUN_MUT[k]
    W = H.mutant(tmp_path, "wbd_walk", pairs)
    with pytest.raises(CAUGHT):
        check(W, monkeypatch, tmp_path)
