"""W12-RK, `wrk_walk`: мутанты прохода (копии модуля), `run` (реестр до чтения данных, отказ при существующем файле, d / t_plus / rv = rck побитно, F > 0 и конечен, временный файл),
`check` (только читает; сверка записанного ряда). Пути выходов, реестр, загрузка и rck — подмена в tmp_path; боевой `data/regen/harj_struct/W12/` и реестр не трогаются, реальной RV нет.
Seeds: 82501 (мир pos), 82520…82529 (зарезервированы под `run`; здесь используется мир 82501), 75000 в `check` — seed автора (жёстко в коде `check`, не мой). `a_*` — проверки; мутант обязан уронить свою по подстроке."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_s18_wrk_ver as V
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wrk_walk as WW

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
VS = tuple(WW.VARS)
PLUS1_POOL = ('pool = pool or (lambda a: RL.pool_of("CK", None, D["x"], a))', 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a))')
G_TP = ('if len(P) and D["tp"][P].max() > D["d"][a]:', "if False:")
G_PREF = ("if not np.array_equal(P, np.arange(len(P))):", "if False:")


# ---------- проверки прохода: wm — модуль (честный или мутантная копия `wrk_walk`) ----------

def a_pit(wm, mp):
    V.pit_check(wm, V.world("pos", V.S["pos"]), V.sel(10, 40), mp, vs=("rk1",), seed=82580)


def a_recon(wm, mp):
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(mp, wm, V.sel(30))
    W = wm.walk(Ds, VS)
    for v in VS:
        df = wm.assemble(Ds, v, W[v])
        for a, (_, b, F) in V.recon(Ds, df, v).items():
            assert np.allclose(df["F"].to_numpy()[a:b], F, rtol=1e-8), "%s: F ≠ независимому восстановлению" % v


def a_guard(wm, mp):
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(mp, wm, V.sel(12))
    from models_v2.s18 import r_loss as RL
    V.expect_refuse(lambda: wm.walk(Ds, ("rk1",), pool=lambda a: np.append(RL.pool_of("CK", None, Ds["x"], a), a)), "пул с парой t⁺ > D: не отказано")
    V.expect_refuse(lambda: wm.walk(Ds, ("rk1",), pool=lambda a: RL.pool_of("CK", None, Ds["x"], a)[::-1]), "пул не префикс: не отказано")


def a_abl(wm, mp):
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(mp, wm, V.sel(30))
    for a, b, r in wm.walk(Ds, ("rk1", "rk1a"))["rk1a"]:
        assert (r["p"][12:18] == 0).all(), "abl: Σ не постоянна (w ≠ 0)"


def a_ctrl(wm, mp):
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(mp, wm, V.sel(30))
    for a, b, r in wm.walk(Ds, ("rk1c",))["rk1c"]:
        assert np.isnan(r["p"][4:9]).all() and np.isfinite(r["p"][9:12]).all(), "ctrl: не одна мера (p4…p8 должны быть NaN)"


def a_phi_of(wm, mp):
    dates = pd.bdate_range("2020-01-01", periods=40)
    z2 = np.arange(40, dtype=float) ** 1.5
    tp = dates[[6, 10, 29]].to_numpy("datetime64[ns]")
    phi = wm.phi_of(dates, z2, tp)
    for r, p in zip(phi, (6, 10, 29)):
        assert r[0] == z2[p] and abs(r[1] - z2[p - 4: p + 1].mean()) <= 1e-12, "φ ≠ (z2 дня t⁺, среднее z2 за 5 сессий, оканчивающихся t⁺)"


def a_cols(wm, mp):
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(mp, wm, V.sel(30))
    df = wm.assemble(Ds, "rk1", wm.walk(Ds, ("rk1",))["rk1"])
    for a, (mp_, Pp_, g1, gc) in V.recon_cols(Ds, df, "rk1").items():
        b = a + len(mp_)
        for col, ref in (("m_prior", mp_), ("P_prior", Pp_), ("w_rv", g1), ("k_common", gc)):
            assert np.allclose(df[col].to_numpy()[a:b], ref, rtol=1e-8, atol=1e-10), "колонка %s ≠ независимому значению" % col


def a_inactive(wm, mp):
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(mp, wm, V.sel(0))
    W = wm.walk(Ds, ("rk1",), pool=lambda a: np.arange(100))
    df = wm.assemble(Ds, "rk1", W["rk1"])
    assert not df["active"].any() and df["F"].to_numpy().tobytes() == Ds["FA"].tobytes(), "до включения F ≠ F_A побитно"


def a_frame(wm, mp):
    d = pd.bdate_range("2014-06-02", periods=2199)
    x = pd.DataFrame({"d": d[:2198], "t_plus": d[1:2199]})
    x2 = x.copy()
    x2.loc[500:, ["d", "t_plus"]] = (x2.loc[500:, ["d", "t_plus"]] + pd.Timedelta(days=3)).to_numpy()
    FA = np.full(2198, 4e-4)
    assert np.flatnonzero(wm.frame(x2, FA, None, None, None)["brk"]).tolist() == [0, 500], "разрыв цепочки: d_i ≠ t⁺_{i−1}"
    xb = x.copy()
    xb.loc[7, "t_plus"] = xb.loc[7, "d"]
    V.expect_refuse(lambda: wm.frame(xb, FA, None, None, None), "d ≥ t⁺: не отказано")


WM = {
    "RK-w01_zakryto_plus_1_bez_storozha": ([PLUS1_POOL, G_TP, G_PREF], a_pit, "порча будущего"),
    "RK-w02_storozh_pary_posle_D_snyat": ([G_TP], a_guard, "не отказано"),
    "RK-w03_storozh_prefiksa_snyat": ([G_PREF], a_guard, "не отказано"),
    "RK-w04_kT_po_strokam_mesyaca": ([('kT = KM.k_T(fc["h"][P], Y)', 'kT = KM.k_T(fc["h"][:b], D["rv"][:b])')], a_pit, "порча будущего"),
    "RK-w05_phi_standartizaciya_po_vsem_strokam": ([('KM.std_phi(D["phi"][:b], P)', 'KM.std_phi(D["phi"][:b], np.arange(b))')], a_pit, "порча будущего"),
    "RK-w06_abl_s_uslovnoj_sigma": ([('if s["sig"] == "const":', "if False:")], a_abl, "Σ не постоянна"),
    "RK-w07_diag_s_polovinoj_P": ([('"rk1d": dict(id="W12-RK1d", k=2, sig="cond", point=True)', '"rk1d": dict(id="W12-RK1d", k=2, sig="cond", point=False)')], a_recon, "восстановлению"),
    "RK-w08_ctrl_dve_mery": ([('"rk1c": dict(id="W12-RK1c", k=1,', '"rk1c": dict(id="W12-RK1c", k=2,')], a_ctrl, "одна мера"),
    "RK-w09_cel_pulа_sdvinuta_na_den": ([("Y = D[\"rv\"][:nP]", "Y = D[\"rv\"][1:nP + 1]")], a_pit, "порча будущего"),
    "RK-w10_phi_budushchaya_sessiya": ([("np.column_stack([z2[pos], ", "np.column_stack([z2[pos + 1], ")], a_phi_of, "φ ≠"),
    "RK-w11_phi_okno_4_vmesto_5": ([("for j in range(NZ5)]", "for j in range(NZ5 - 1)]")], a_phi_of, "φ ≠"),
    "RK-w12_vklyuchenie_100_par": ([("active=nP >= RW.MIN_POOL", "active=nP >= 100")], a_inactive, "до включения"),
    "RK-w13_do_vklyucheniya_ne_FA": ([('np.where(done, np.exp(lnF), D["FA"])', 'np.where(done, np.exp(lnF), D["rv"])')], a_inactive, "до включения"),
    "RK-w16_w_rv_i_k_common_pereputany": ([('= r["mp"], r["Pp"], r["wrv"], r["kc"]', '= r["mp"], r["Pp"], r["kc"], r["wrv"]')], a_cols, "колонка"),
    "RK-w17_m_prior_i_P_prior_pereputany": ([('= r["mp"], r["Pp"], r["wrv"], r["kc"]', '= r["Pp"], r["mp"], r["wrv"], r["kc"]')], a_cols, "колонка"),
    "RK-w14_razryv_cepochki_ne_otmechen": ([("brk = np.r_[True, d[1:] != tp[:-1]]", "brk = np.r_[True, np.zeros(len(d) - 1, bool)]")], a_frame, "разрыв"),
    "RK-w15_proverka_d_lt_tplus_snyata": ([("(tp.is_monotonic_increasing and tp.is_unique and (d < tp).all())", "True")], a_frame, "не отказано"),
}


@pytest.mark.parametrize("k", list(WM), ids=list(WM))
def test_walk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, chk, why = WM[k]
    wm = V.mutant(tmp_path, "wrk_walk", pairs)
    with pytest.raises(AssertionError) as ei:
        chk(wm, monkeypatch)
    assert why in str(ei.value), "поймана не по своей причине: %s" % str(ei.value)[:120]


def test_walk_control_copy_clean(tmp_path, monkeypatch):
    wm = V.mutant(tmp_path, "wrk_walk", [], "ctl")
    for chk in (a_pit, a_recon, a_guard, a_abl, a_ctrl, a_phi_of, a_cols, a_inactive, a_frame):
        monkeypatch.undo()
        chk(wm, monkeypatch)


# ---------- run ----------

class Env:
    """Подмена в tmp_path: OUT, реестр (require), load (кадр Ds), rck (d, t_plus, rv из Ds), месяцы."""

    def __init__(self, wm, mp, tmp, registered=True, rv_shift=None):
        self.wm, self.log, self.Ds = wm, [], V.world("pos", V.S["pos2"])
        self.out = tmp / "out"
        mp.setattr(wm, "OUT", self.out)
        V.restrict(mp, wm, V.sel(8, 9))

        def req(team, cfg, trials=None):
            self.log.append("require")
            if not registered:
                raise SystemExit("%s: нет в реестре — счёт отказан" % cfg)
        mp.setattr(REG, "require", req)
        mp.setattr(wm, "load", lambda: self.log.append("load") or self.Ds)
        ref = pd.DataFrame({"d": self.Ds["x"]["d"].to_numpy(), "t_plus": self.Ds["x"]["t_plus"].to_numpy(), "rv": self.Ds["rv"].copy()})
        if rv_shift is not None:
            ref.loc[rv_shift, "rv"] = np.nextafter(ref.loc[rv_shift, "rv"], np.inf)
        ref.to_parquet(tmp / "rck.parquet")
        mp.setattr(WFD, "RCK", tmp / "rck.parquet")


def a_run_order(wm, mp, tmp):
    e = Env(wm, mp, tmp, registered=False)
    V.expect_refuse(lambda: wm.run("rk1"), "run без реестра: не отказан")
    assert e.log == ["require"], "run прочитал данные до проверки реестра: %s" % e.log


def a_run_exists(wm, mp, tmp):
    e = Env(wm, mp, tmp)
    e.out.mkdir(parents=True)
    f = e.out / "W12-RK1.parquet"
    f.write_bytes(b"OLD")
    V.expect_refuse(lambda: wm.run("rk1"), "run при существующем файле: не отказан")
    assert f.read_bytes() == b"OLD" and "load" not in e.log, "существующий файл изменён или данные прочитаны до отказа"


def a_run_ok(wm, mp, tmp):
    e = Env(wm, mp, tmp)
    df = wm.run("rk1")
    f = e.out / "W12-RK1.parquet"
    back = pd.read_parquet(f)
    assert e.log == ["require", "load"] and len(back) == 2198 and np.isfinite(back["F"]).all() and (back["F"] > 0).all()
    assert list((e.out / "_part").iterdir()) == [] and np.array_equal(back["rv"].to_numpy(), e.Ds["rv"]) and len(df) == 2198


def a_run_rv(wm, mp, tmp):
    e = Env(wm, mp, tmp, rv_shift=100)
    V.expect_refuse(lambda: wm.run("rk1"), "rv ≠ rck на 1 ulp: не отказано")
    assert not (e.out / "W12-RK1.parquet").exists(), "файл записан при rv ≠ rck"


def a_run_F(wm, mp, tmp):
    e = Env(wm, mp, tmp)
    orig = wm.assemble

    def bad(D, var, parts):
        df = orig(D, var, parts)
        df.loc[df.index[900], "F"] = -1.0
        return df
    mp.setattr(wm, "assemble", bad)
    V.expect_refuse(lambda: wm.run("rk1"), "F ≤ 0: не отказано")
    assert not (e.out / "W12-RK1.parquet").exists(), "файл записан при F ≤ 0"


RUNS = (a_run_order, a_run_exists, a_run_ok, a_run_rv, a_run_F)
RM = {
    "RK-r01_reestr_posle_zagruzki": ([('    REG.require(TEAM, spec(var)["id"])       # реестр до прогона — до любого чтения данных\n', ""),
                                      ("    D = load()\n    df = assemble", '    D = load()\n    REG.require(TEAM, spec(var)["id"])\n    df = assemble')], a_run_order, "до проверки реестра"),
    "RK-r02_perezapis_razreshyon": ([("    if f.exists():\n        raise SystemExit", "    if False:\n        raise SystemExit")], a_run_exists, "не отказан"),
    "RK-r03_rv_ne_sverena_s_rck": ([("if len(df) != WFD.N_D or not all(", "if len(df) != WFD.N_D or False and not all(")], a_run_rv, "не отказано"),
    "RK-r04_F_otricatelnyj_zapisan": ([("if not (np.isfinite(df[\"F\"]).all() and (df[\"F\"] > 0).all()):", "if False:")], a_run_F, "не отказано"),
}


def test_run_honest(tmp_path, monkeypatch):
    for i, f in enumerate(RUNS):
        monkeypatch.undo()
        (tmp_path / str(i)).mkdir()
        f(WW, monkeypatch, tmp_path / str(i))


@pytest.mark.parametrize("k", list(RM), ids=list(RM))
def test_run_mutant_caught(tmp_path, monkeypatch, k):
    pairs, chk, why = RM[k]
    wm = V.mutant(tmp_path, "wrk_walk", pairs)
    (tmp_path / "e").mkdir()
    with pytest.raises(AssertionError) as ei:
        chk(wm, monkeypatch, tmp_path / "e")
    assert why in str(ei.value), "поймана не по своей причине: %s" % str(ei.value)[:120]


# ---------- check ----------

def _snap(d) -> dict:
    return {str(p.relative_to(d)): p.stat().st_mtime_ns for p in sorted(d.rglob("*")) if p.is_file()} if d.exists() else {}


def a_check_unsaved(wm, mp, tmp):
    e = Env(wm, mp, tmp)
    mp.setattr(wm, "syn_frame", lambda: V.F0())
    bad = wm.check()
    assert bad == [] and not e.out.exists(), "check (ряды не записаны): писал в OUT или нашёл расхождение %s" % bad


def a_check_saved(wm, mp, tmp):
    e = Env(wm, mp, tmp)
    e.out.mkdir(parents=True)
    W = wm.walk(e.Ds, VS)
    for v in VS:
        wm.assemble(e.Ds, v, W[v]).to_parquet(e.out / (wm.VARS[v]["id"] + ".parquet"), index=False)
    before = _snap(e.out)
    assert wm.check() == [] and _snap(e.out) == before, "check (ряды записаны): писал в OUT или нашёл расхождение"
    f = e.out / "W12-RK1.parquet"
    df = pd.read_parquet(f)
    df.loc[df.index[900], "F"] = np.nextafter(df.loc[df.index[900], "F"], np.inf)
    df.to_parquet(f, index=False)
    assert wm.check(), "check не заметил подмену F на 1 ulp в записанном ряду"


CM = {
    "RK-c01_check_pishet_fajl": ([("    saved = {v: OUT / (VARS[v][\"id\"] + \".parquet\") for v in VARS}\n    bad = []",
                                   "    saved = {v: OUT / (VARS[v][\"id\"] + \".parquet\") for v in VARS}\n    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / 'x.txt').write_text('x')\n    bad = []")], a_check_unsaved, "писал в OUT"),
    "RK-c02_sverka_zapisannogo_snyata": ([("bad += [] if same else", "bad += [] if True else")], a_check_saved, "не заметил"),
    "RK-c03_sverka_po_chasti_kolonok": ([("all(old[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns)", "all(old[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in ('d', 't_plus'))")], a_check_saved, "не заметил"),
}


def test_check_honest(tmp_path, monkeypatch):
    for i, f in enumerate((a_check_unsaved, a_check_saved)):
        monkeypatch.undo()
        (tmp_path / str(i)).mkdir()
        f(WW, monkeypatch, tmp_path / str(i))


@pytest.mark.parametrize("k", list(CM), ids=list(CM))
def test_check_mutant_caught(tmp_path, monkeypatch, k):
    pairs, chk, why = CM[k]
    wm = V.mutant(tmp_path, "wrk_walk", pairs)
    (tmp_path / "e").mkdir()
    with pytest.raises(AssertionError) as ei:
        chk(wm, monkeypatch, tmp_path / "e")
    assert why in str(ei.value), "поймана не по своей причине: %s" % str(ei.value)[:120]
