"""W15-HR, тестировщик: `whr_walk` — независимое решение месяца (оракул на numpy), свойство mean_T A = 1 на применённом множителе (№ 205), гнездо (нейтральная точка = W9 побитно),
PIT («закрыто + 1», стандартизация по T ∪ R / по всей выборке, штраф на свободном члене, маска W9), входы кадра (Δ, ln K1/W9, опора K1 сохраняется), порядок записи (№ 174), `--check` без записи (№ 123).
Мутанты — копии модуля в tmp_path (`H.mutant`), основное дерево не меняется. Seeds 85500 (нуль), 85501 (PIT), 85502 (эффект). Реальная RV не используется (кадр rv = NaN, синтетика над W9);
запись выходов — только в tmp_path и после заглушки реестра; допуск 95500…95599 не вызывается."""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

import s18_whr_helpers as H
from models_v2.s18 import whr_walk as W0
from models_v2.s18 import wk_syn as KS

guard = H.guard
CAUGHT = H.CAUGHT + (ValueError, np.linalg.LinAlgError, IndexError, KeyError)
VARS = ("hr1", "hrk")


def F(G, D, v, pool=None):
    return G.assemble(D, v, G.walk(D, v, pool))["F"].to_numpy()


def w_oracle(G, tmp, mp):
    De = H.world("eff", H.SEED_EFF)
    act = H.active_months(De)
    assert len(act) == 75 and pd.Timestamp(De["d"][act[0][0]]).date().isoformat() == "2020-08-03", "стенд: 75 активных месяцев с 2020-08-03"
    for v in VARS:
        parts = G.walk(De, v)
        assert [r["active"] for _, _, r in parts] == [bool(len(__import__("models_v2.s18.r_loss", fromlist=["x"]).pool_of("CK", None, De["x"], a)) >= 630) for a, _ in H.months(De)], "активность месяцев ≠ оракулу"
        for a, b, r in [p for p in parts if p[2]["active"]][:: 9] + [p for p in parts if p[2]["active"]][-1:]:
            want, act_ = H.oracle_month(De, v, a, b)
            assert act_ and np.max(np.abs(r["lnA"] - want)) < 1e-9, "%s месяц %s: ln A ≠ оракулу (%.2e)" % (v, pd.Timestamp(De["d"][a]).date(), np.max(np.abs(r["lnA"] - want)))


def w_level(G, tmp, mp):
    for D in (H.world("null", H.SEED_NULL), H.world("eff", H.SEED_EFF)):
        for v in VARS:
            bad = G.SW._prop_bad(D, G.walk(D, v))
            assert not bad, bad[:3]


def w_nest(G, tmp, mp):
    Dn = H.world("null", H.SEED_NULL)
    empty = lambda a: np.array([], int)  # noqa: E731
    for v in VARS:
        assert F(G, Dn, v, empty).tobytes() == Dn["F0"].tobytes(), "%s: пустой пул — F ≠ W9 побитно" % v
    mp.setattr(G, "LAM", np.array([0.0, 1e300]))
    for v in VARS:
        assert F(G, Dn, v).tobytes() == Dn["F0"].tobytes(), "%s: λ_L → ∞ — F ≠ W9 побитно" % v
    mp.undo()
    assert F(G, H.copy_world(Dn, delta=np.zeros(len(Dn["d"]))), "hr1").tobytes() == Dn["F0"].tobytes(), "Δ ≡ 0 (опора = K1): HR1 ≠ W9 побитно"
    df = G.assemble(Dn, "hr1", G.walk(Dn, "hr1"))
    inact = ~df["active"].to_numpy() | df["masked"].to_numpy()
    assert inact.any() and df["F"].to_numpy()[inact].tobytes() == Dn["F0"][inact].tobytes(), "до включения и в маске F ≠ W9 копией"


def w_pit(G, tmp, mp):
    Ds = H.world("eff", H.SEED_PIT)
    D = H.frame()
    act = H.active_months(D)
    rng = np.random.default_rng(H.SEED_PIT)
    fb = {v: F(G, Ds, v) for v in VARS}
    pos = [a for a, _ in H.months(D)]
    for i in (act[10][0] + 5, act[40][0] + 3, act[70][0] + 9):
        ds = D["d"][i]
        C = H.copy_world(Ds)
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, int(ft.sum())))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, int(fd.sum())))
        C["delta"][fd] += rng.normal(0, 0.3, int(fd.sum()))
        C["k1"][fd] += rng.normal(0, 0.3, int(fd.sum()))
        for v in VARS:
            assert F(G, C, v)[: i + 1].tobytes() == fb[v][: i + 1].tobytes(), "%s: порча будущего меняет F ≤ d* (%s)" % (v, pd.Timestamp(ds).date())
        a = max(p for p in pos if p <= i)
        from models_v2.s18 import r_loss as RL
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        for key in ("rv", "delta"):
            C2 = H.copy_world(Ds)
            C2[key][j] = C2[key][j] * 50.0 if key == "rv" else C2[key][j] + 1.0
            assert F(G, C2, "hr1")[a: i + 1].tobytes() != fb["hr1"][a: i + 1].tobytes(), "проверка PIT слепа: «%s» пары пула" % key


def w_pool_guard(G, tmp, mp):
    Dn = H.world("null", H.SEED_NULL)
    from models_v2.s18 import r_loss as RL
    for v in VARS:
        H.expect_refuse(lambda: G.walk(Dn, v, lambda a: np.append(RL.pool_of("CK", None, Dn["x"], a), a)), "«закрыто + 1» (%s)" % v)
        H.expect_refuse(lambda: G.walk(Dn, v, lambda a: RL.pool_of("CK", None, Dn["x"], min(a + 25, len(Dn["d"]) - 1))), "пул следующего месяца (%s)" % v)


def w_inputs(G, tmp, mp):
    D = G.load()
    from models_v2.s18 import whr_graph as GR
    A = GR.arch()
    w9 = pd.read_parquet(GR.FILES["w9"], columns=["F"])["F"].to_numpy(float)
    assert D["F0"].tobytes() == w9.tobytes(), "F0 ≠ W9-U1n побитно"
    mk = D["mask_hr"]
    assert int(mk.sum()) == 1 and np.array_equal(mk, GR.UW.load()["masks"]["main"]), "маска HR ≠ маске W9"
    assert D["k1"].tobytes() == (np.log(A["x"]["K1"].to_numpy(float)) - np.log(w9)).tobytes(), "вход HRk ≠ ln(K1/W9)"
    assert D["delta"].tobytes() == (np.log(GR.copy(A, "RV")["F"]) - np.log(w9)).tobytes(), "Δ ≠ ln F_копия(RV) − ln W9"
    assert np.abs(D["delta"][~mk]).max() > 0.1


def w_k1_kept(G, tmp, mp):
    D = H.frame()
    from models_v2.s18 import whr_graph as GR
    orig = GR.copy

    def fk(A, name, over=None):
        c = orig(A, name, over)
        return dict(c, F=np.nextafter(c["F"], np.inf)) if name == "K1" else c
    mp.setattr(G.GR, "copy", fk)
    H.expect_refuse(lambda: G.inputs(D), "основной вход K1 ≠ W9 побитно")


def w_w9_sha(G, tmp, mp):
    D = H.frame()
    mp.setattr(G, "W9_SHA", "0" * 64)
    H.expect_refuse(lambda: G.load_w9(D), "чужой sha W9-U1n")
    mp.undo()
    H.expect_refuse(lambda: G.load_w9(dict(D, d=D["d"][::-1].copy())), "даты W9 ≠ rck")


def w_syn_nan(G, tmp, mp):
    D = G.syn_frame()
    assert np.isnan(D["rv"]).all() and D["x"]["rv"].isna().all(), "кадр синтетики: rv ≠ NaN (реальная RV t⁺ в кадре)"


def _bomb(*a, **k):
    raise AssertionError("load вызван до отказа (чтение данных до проверки реестра / файла)")


def w_run_require(G, tmp, mp):
    calls = []

    def req(team, rid):
        calls.append((team, rid))
        raise SystemExit("не зарегистрирован")
    mp.setattr(G.REG, "require", req)
    mp.setattr(G, "load", _bomb)
    mp.setattr(G, "OUT", tmp / "out")
    H.expect_refuse(lambda: G.run("hr1"), "run без регистрации")
    assert calls == [("HR", "W15-HR1")] and not (tmp / "out").exists(), "реестр не опрошен / выходы созданы при отказе"


def w_run_once(G, tmp, mp):
    out = tmp / "out"
    out.mkdir()
    f = out / "W15-HR1.parquet"
    f.write_bytes(b"x")
    mp.setattr(G.REG, "require", lambda team, rid: None)
    mp.setattr(G, "load", _bomb)
    mp.setattr(G, "OUT", out)
    H.expect_refuse(lambda: G.run("hr1"), "повторная запись")
    assert f.read_bytes() == b"x"


def _run_env(G, tmp, mp, nan_f=False):
    De = H.world("eff", H.SEED_EFF)
    De = dict(De, x=De["x"].assign(rv=De["rv"]))       # синтетическая RV в кадре — вместо архивной rck (реальная RV не читается)
    ref = pd.DataFrame({"d": De["x"]["d"].to_numpy(), "t_plus": De["x"]["t_plus"].to_numpy(), "rv": De["rv"]})
    out = tmp / "out"
    mp.setattr(G.REG, "require", lambda team, rid: None)
    mp.setattr(G, "load", lambda: De)
    mp.setattr(G, "OUT", out)
    mp.setattr(G.SW, "_prop_bad", lambda D, parts: [])
    mp.setattr(G.WFD, "N_D", len(De["d"]))
    ora = G.assemble

    def asm(D, v, parts):
        df = ora(D, v, parts)
        if nan_f:
            df.loc[5, "F"] = np.nan
        return df
    mp.setattr(G, "assemble", asm)
    mp.setattr(G, "pd", types.SimpleNamespace(read_parquet=lambda *a, **k: ref, DataFrame=pd.DataFrame))
    return out


def w_run_no_write_before_refusal(G, tmp, mp):
    out = _run_env(G, tmp, mp, nan_f=True)
    H.expect_refuse(lambda: G.run("hr1"), "F не конечен")
    assert not out.exists() or not list(out.rglob("*.parquet")), "запись до отказа (№ 174)"


def w_run_honest_write(G, tmp, mp):
    out = _run_env(G, tmp, mp)
    wrote = {}
    mp.setattr(pd.DataFrame, "to_parquet", lambda self, p, **k: (wrote.update(cols=list(self.columns), n=len(self)), open(p, "wb").write(b"x"))[1])
    G.run("hr1")
    assert (out / "W15-HR1.parquet").exists() and wrote["n"] == 2198 and {"F", "F_W9", "u", "lnA"} <= set(wrote["cols"]), "честная запись не прошла"
    H.expect_refuse(lambda: G.run("hr1"), "вторая запись")


def w_check_readonly(G, tmp, mp):
    cp = G.__file_copy__.parent
    before = sorted(p.name for p in cp.iterdir())
    assert G.check() == []
    assert sorted(p.name for p in cp.iterdir()) == before, "--check записал файл (№ 123)"


def w_main(G, tmp, mp):
    assert G.main([]) == 2, "без аргументов rc ≠ 2"
    H.expect_refuse(lambda: G.main(["--run", "zz"]), "неизвестный вариант")


def w_assemble(G, tmp, mp):
    De = H.world("eff", H.SEED_EFF)
    parts = G.walk(De, "hr1")
    df = G.assemble(De, "hr1", parts)
    assert df["F_W9"].to_numpy().tobytes() == De["F0"].tobytes() and df["u"].to_numpy().tobytes() == De["delta"].tobytes()
    assert G.assemble(De, "hrk", G.walk(De, "hrk"))["u"].to_numpy().tobytes() == De["k1"].tobytes(), "HRk: вход u ≠ ln(K1/W9)"
    assert len(df) == 2198 and df["masked"].sum() == 1 and (df["refit"].to_numpy() <= df["d"].to_numpy()).all()


HONEST = [w_oracle, w_level, w_nest, w_pit, w_pool_guard, w_inputs, w_k1_kept, w_w9_sha, w_syn_nan, w_run_require, w_run_once, w_run_no_write_before_refusal, w_run_honest_write,
          w_check_readonly, w_main, w_assemble]
_PL = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
_GD = '        if len(P) and D["tp"][P].max() > D["d"][a]:\n            raise SystemExit("пул содержит пару с t⁺ > D — отказ")\n'
_STD = '    XT, XR = M.std(u[T][:, None], u[R[okR]][:, None])\n'
_FIN = "    lnA[okR], m, nclip = SM.final(hT, hR)\n"
_LT = "    lnT, _, ncT = _applied(hT, hT, np.ones(len(T), bool))"
_APP_K = "    lnA[okR], m, nclip = SM.final(hT, hR)\n    lnA[okR] += 0.05\n"
MUT = {
    "WM01_pul_sleduyushchego_mesyaca_bez_storozha": ([(_PL, 'pool = pool or (lambda a: RL.pool_of("CK", None, x, min(a + 25, len(x) - 1)))'), (_GD, "")], w_pit),
    "WM02_storozh_pula_snyat": ([(_GD, "")], w_pool_guard),
    "WM03_pul_zakryto_plus_1_oracle": ([(_PL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))'), (_GD, "")], w_oracle),
    "WM04_standartizaciya_po_T_i_R": ([(_STD, "    _Z = np.r_[u[T], u[R[okR]]]\n    XT, XR = M.std(_Z[:, None], _Z[:, None])\n    XT, XR = XT[:len(T)], XR[len(T):]\n")], w_pit),
    "WM05_standartizaciya_po_vsej_vyborke": ([(_STD, "    _m, _s = u[~mask].mean(), u[~mask].std(ddof=1)\n    XT = np.c_[np.ones(len(T)), np.clip((u[T] - _m) / _s, -4, 4)]\n    XR = np.c_[np.ones(int(okR.sum())), np.clip((u[R[okR]] - _m) / _s, -4, 4)]\n")], w_oracle),
    "WM06_shtraf_na_svobodnom_chlene": ([("LAM = np.array([0.0, QM.LAM_L])", "LAM = np.array([QM.LAM_L, QM.LAM_L])")], w_oracle),
    "WM07_lambda_ne_025": ([("LAM = np.array([0.0, QM.LAM_L])", "LAM = np.array([0.0, 0.5])")], w_oracle),
    "WM08_kT_primenyon": ([(_FIN, _APP_K)], w_level),
    "WM09_mutant_a_clip_h_minus_mean": ([(_FIN, "    lnA[okR], m, nclip = np.clip(hR - hT.mean(), (hT - hT.mean()).min(), (hT - hT.mean()).max()), float(hT.mean()), 0\n")], w_level),
    "WM10_pokazateli_urovnya_ne_iz_primenyonnogo_oracle": ([(_FIN, _APP_K), (_LT, "    lnT, ncT = hT - np.log(np.mean(np.exp(hT))), 0")], w_oracle),
    "WM11_maska_ne_W9": ([('mask_hr=D["masks"]["main"].copy()', 'mask_hr=np.zeros_like(D["masks"]["main"])')], w_inputs),
    "WM12_neytralnaya_tochka_ne_W9_pobitovo": ([("F = np.where(done, F0 * np.exp(lnA), F0)", "F = np.where(done, F0 * np.exp(lnA), F0 * (1 + 1e-12))")], w_nest),
    "WM13_vhod_HRk_ne_ln_K1_W9": ([('k1=np.log(K1) - np.log(D["F0"])', 'k1=np.log(D["F0"]) - np.log(K1)')], w_inputs),
    "WM14_vhod_HRk_to_zhe_chto_HR1": ([('"hrk": dict(id="W15-HRk", inp="k1")', '"hrk": dict(id="W15-HRk", inp="delta")')], w_assemble),
    "WM15_znak_delta": ([('delta=np.log(c1["F"]) - np.log(c0["F"])', 'delta=np.log(c0["F"]) - np.log(c1["F"])')], w_inputs),
    "WM16_osnovnoy_vhod_K1_podmenyon_na_RV": ([('c1, c0 = GR.copy(A, "RV", over), GR.copy(A, "K1", over)', 'c1, c0 = GR.copy(A, "RV", over), GR.copy(A, "RV", over)')], w_inputs),
    "WM17_proverka_K1_eq_W9_snyata": ([('    if over is None and c0["F"].tobytes() != D["F0"].tobytes():', "    if False:")], w_k1_kept),
    "WM18_sha_W9_ne_proveryaetsya": ([("    if check and WFD.sha_file(GR.FILES[\"w9\"]) != W9_SHA:", "    if False:")], w_w9_sha),
    "WM19_syn_frame_s_realnoy_RV": ([("return KS.with_rv(dict(D, x=D[\"x\"].assign(rv=nan)), nan)", "return KS.with_rv(D, D[\"rv\"])")], w_syn_nan),
    "WM20_run_bez_registracii": ([('    REG.require("HR", spec(var)["id"])       # реестр до прогона — до чтения данных\n', "")], w_run_require),
    "WM21_run_registraciya_posle_chteniya": ([('    REG.require("HR", spec(var)["id"])       # реестр до прогона — до чтения данных\n    f = OUT', "    f = OUT"), ("    D = load()\n    parts = walk(D, var)\n    bad", '    D = load()\n    REG.require("HR", spec(var)["id"])\n    parts = walk(D, var)\n    bad')], w_run_require),
    "WM22_povtornaya_zapis_razreshena": ([('    if f.exists():\n        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)\n', "")], w_run_once),
    "WM23_zapis_do_proverki_konechnosti": ([('    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):', "    if False:")], w_run_no_write_before_refusal),
    "WM24_check_pishet_fayl": ([("    from models_v2.s18 import whr_syn as SY\n    bad = []\n", '    from models_v2.s18 import whr_syn as SY\n    open(__file__ + ".out", "w").write("x")\n    bad = []\n')], w_check_readonly),
    "WM25_vklyuchenie_ne_630": ([("active=len(P) >= RW.MIN_POOL", "active=len(P) >= RW.MIN_POOL - 25")], w_oracle),
    "WM26_main_bez_rc2": ([("    print(__doc__)\n    return 2\n", "    print(__doc__)\n    return 0\n")], w_main),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_walk(tmp_path, monkeypatch, c):
    c(H.mutant(tmp_path, "whr_walk", [], "h"), tmp_path, monkeypatch)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_walk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    G = H.mutant(tmp_path, "whr_walk", pairs, "x")
    with pytest.raises(CAUGHT):
        check(G, tmp_path, monkeypatch)


def test_real_module_oracle_and_level_honest(tmp_path, monkeypatch):
    """Настоящий модуль (не копия): оракул месяца, свойство уровня, гнездо — те же проверки."""
    for c in (w_oracle, w_level, w_nest):
        c(W0, tmp_path, monkeypatch)


def test_oracle_sensitive_to_input_and_world():
    """Оракул не вырожден: нулевой и эффект-мир дают разные ln A; hr1 и hrk различаются; наклон ненулевой в эффект-мире."""
    De = H.world("eff", H.SEED_EFF)
    a, b = H.active_months(De)[30]
    l1, _ = H.oracle_month(De, "hr1", a, b)
    lk, _ = H.oracle_month(De, "hrk", a, b)
    ln, _ = H.oracle_month(H.world("null", H.SEED_NULL), "hr1", a, b)
    assert np.abs(l1 - lk).max() > 1e-6 and np.abs(l1 - ln).max() > 1e-6 and np.abs(l1).max() > 1e-4


def test_world_is_pit_seed_reproducible():
    """Синтетика: тот же seed → те же ряды; чужой seed → другие; RV синтетики ≠ NaN, F0 = W9."""
    from models_v2.s18 import whr_syn as SY
    D = H.frame()
    r1, r2 = SY.eff(D, H.SEED_EFF), SY.eff(D, H.SEED_EFF)
    assert r1.tobytes() == r2.tobytes() and SY.eff(D, H.SEED_EFF + 7).tobytes() != r1.tobytes()
    assert np.isfinite(r1).all() and KS.with_rv(D, r1)["rv"].tobytes() == r1.tobytes()
