"""S-B10-EVAL-2 (Ж-260, E2.G3), тестировщик: `b10_comp_m` (меры, правило COMP), `b10_comp_stab.summary`, `b10_comp.decomp/comp/check` на синтетическом мире (60 дат, 3 месяца, первые 12 дат неактивны); пишется только tmp.
Мутации разд. 10.6: выброшенная дата и неверный референс ломают тождество (№ 138 / 153); ρ_PK по всем датам, включая неактивные нули; R_c по суммам со знаком вместо модулей; COMP по порогу, вписанному в текст; «π и C обучаются» при b̂ ≠ 0 менее чем в 20 % месяцев.
Мутант — настоящая функция, подменённая через monkeypatch; таблицы пишутся мутантом, проверка `check` идёт настоящим пересчётом (либо мутантные таблицы подаются и как файлы, и как «пересчёт» — тогда ловит тождество / правило)."""
import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import b10_comp as CP
from models_v2.s18 import b10_comp_m as M
from models_v2.s18 import b10_comp_stab as ST

N, N_INACT = 60, 12
VARS = ("b10", "b10p", "b10f", "b10c", "b10s")


def mk_L(seed=0, leak_inactive=False, ref_pi_shift=0.0):
    """ln F = ln B + π(ln C − ln B) + β·g — формула разд. 1.1 с точностью до платёжных деталей; вне активных дат ряд ≡ референс (π, ln C, β равны) — все части нулевые."""
    rng = np.random.default_rng(seed)
    tp = pd.bdate_range("2020-08-04", periods=N)
    d = tp - pd.offsets.BDay(1)
    lnB = rng.normal(0.0, 0.3, N)
    act = np.arange(N) >= N_INACT
    month = np.repeat(pd.to_datetime(["2020-08-01", "2020-09-01", "2020-10-01"]), N // 3)

    def ser(pi, lnC, bg):
        return dict(pi=pi, pib=pi, lnC=lnC, bg=bg, F=np.exp(lnB + pi * (lnC - lnB) + bg))
    pr, cr, br = rng.uniform(0.2, 0.8, N), rng.normal(0.0, 0.3, N), rng.normal(0.0, 0.01, N)
    refs = {"W5-G": ser(pr, cr, br), "S-RCK": ser(pr + np.where(act, ref_pi_shift, 0.0), cr + np.where(act, 0.01, 0.0), br)}
    S, sers = {}, {}
    for i, v in enumerate(VARS):
        pi = np.where(act, np.clip(pr + 0.05 * rng.normal(size=N) + 0.02 * i, 0.01, 0.99), pr)
        lc = np.where(act, cr + 0.03 * rng.normal(size=N), cr)
        bg = np.where(act, br + 0.002 * rng.normal(size=N), br)
        if leak_inactive:
            pi = pi + np.where(act, 0.0, 0.03)                   # ряд отличается от референса и вне активных дат
        S[v] = ser(pi, lc, bg)
        S[v]["pib"] = 0.5 * (pi + pr)
        sers[v] = pd.DataFrame(dict(active=act, refit_B=month))
    x = pd.DataFrame(dict(t_plus=tp, d=d, rv=np.exp(rng.normal(0.0, 0.5, N))))
    return dict(x=x, lnB=lnB, refs=refs, S=S, sers=sers)


def stab_rows(share_b=0.5, share_theta=0.5, div_share=0.0, sign0=0.9, sign1=0.9, rerun=0.0):
    r = []
    add = lambda s, sec, it, v: r.append(dict(series=s, section=sec, key="", item=it, value=v))
    for it, v in (("share_b_nonzero", share_b), ("share_theta_nonzero", share_theta), ("div_share", div_share), ("sign_hold_0", sign0), ("sign_hold_1", sign1), ("hess_share_abs_corr_gt_09", 0.1), ("hess_n_months_defined", 10.0)):
        add("S-B10", "summary", it, v)
    add("S-B10", "rerun", "share_abs_dlnF_gt_001", rerun)
    for s in ("S-B10P", "S-B10F", "S-B10C", "S-B10S"):
        add(s, "summary", "share_b_nonzero", 0.5), add(s, "summary", "share_theta_nonzero", 0.5)
    return pd.DataFrame(r)


def tables(L=None, **kw):
    L = L or mk_L()
    dec = CP.decomp(L)
    return dict(DECOMP=dec, COMP=CP.comp(L, stab_rows(**kw), dec), STAB=stab_rows(**kw))


def val(df, series, ref, item):
    return float(df[(df["series"] == series) & (df["ref"] == ref) & (df["item"] == item)]["value"].iloc[0])


def write_tables(tmp_path, tb):
    for k in CP.OUT:
        (tmp_path / ("S_B10_%s.csv" % k)).write_text(CP._csv(tb[k]), encoding="utf-8")
    return {k: tmp_path / ("S_B10_%s.csv" % k) for k in CP.OUT}


@pytest.fixture
def box(tmp_path, monkeypatch):
    """OUT → tmp; `build` → заданные таблицы (настоящий пересчёт подменяется синтетическим того же настоящего кода)"""
    def setup(files, recompute):
        monkeypatch.setattr(CP, "OUT", files)
        monkeypatch.setattr(CP, "build", lambda: recompute)
    return setup


def test_parts_known_answer_identity_and_no_problem_on_honest_world():
    L = mk_L()
    for ref, vs in CP.REFS.items():
        for v in vs:
            p = M.parts(L["lnB"], L["S"][v], L["refs"][ref])
            assert np.abs(p["resid"]).max() <= 1e-12 and np.allclose(p["Pr"] + p["Pb"], p["P"], atol=1e-14)
            assert np.abs(p["P"][:N_INACT]).max() == 0.0 and np.abs(p["K"][:N_INACT]).max() == 0.0 and np.abs(p["Bt"][:N_INACT]).max() == 0.0   # вне активных дат все части — нули
    S = dict(pi=np.array([0.6]), pib=np.array([0.6]), lnC=np.array([0.2]), bg=np.array([0.01]), F=np.exp(np.array([0.1 + 0.6 * (0.2 - 0.1) + 0.01])))
    R = dict(pi=np.array([0.4]), pib=np.array([0.4]), lnC=np.array([0.1]), bg=np.array([0.0]), F=np.exp(np.array([0.1 + 0.4 * (0.1 - 0.1)])))
    p = M.parts(np.array([0.1]), S, R)
    assert abs(p["P"][0] - (0.6 - 0.4) * (0.5 * (0.2 + 0.1) - 0.1)) < 1e-15 and abs(p["K"][0] - 0.5 * (0.6 + 0.4) * (0.2 - 0.1)) < 1e-15 and abs(p["Bt"][0] - 0.01) < 1e-15


def test_rho_pk_active_dates_only_known_answer_and_mutant_with_all_dates():
    P, K = np.array([0.0, 0.0, 1.0, 2.0, 3.0]), np.array([0.0, 0.0, -1.0, -2.0, -3.1])
    act, mon = np.array([False, False, True, True, True]), np.array([0, 0, 0, 1, 1])
    a, _ = M.rho_pk(P, K, act, mon)
    assert a < -0.999                                              # только активные: почти −1
    mut = float(np.corrcoef(P, K)[0, 1])
    assert abs(mut - a) < 1e-3                                     # на таком ряду нули не меняют ρ — нужен ряд, где неактивные нули важны
    P2, K2 = np.array([5.0, 0.0, 0.0, 1.0, 2.0, 3.0]), np.array([-5.0, 0.0, 0.0, 1.0, 2.0, 3.0])   # неактивная дата (P, K) — выброс
    act2, mon2 = np.array([False, False, False, True, True, True]), np.array([0, 0, 0, 0, 1, 1])
    a2, _ = M.rho_pk(P2, K2, act2, mon2)
    assert a2 > 0.999 and float(np.corrcoef(P2, K2)[0, 1]) < 0.2                                   # по всем датам — другой ответ
    assert np.isnan(M.rho_pk(np.zeros(5), np.zeros(5), np.ones(5, bool), np.arange(5))[0])         # постоянный ряд: корреляция не определена


def test_r_c_known_answers_modulus_not_signed_sums():
    act = np.ones(2, bool)
    assert M.r_c(np.array([1.0, -1.0]), np.array([-1.0, 1.0]), act) == 1.0                  # полное гашение
    assert M.r_c(np.array([1.0, -1.0]), np.array([1.0, -1.0]), act) == 0.0                  # части усиливают друг друга: по модулям 0 (по суммам со знаком было бы 1)
    P, K = np.array([1.0, -1.0, 5.0]), np.array([1.0, -1.0, 5.0])
    assert M.r_c(P, K, np.array([True, True, False])) == 0.0                                # неактивная дата в меру не входит
    assert np.isnan(M.r_c(np.zeros(3), np.zeros(3), np.ones(3, bool)))
    signed = lambda P_, K_, a_: 1.0 - abs(float((P_[a_] + K_[a_]).sum())) / float(np.abs(P_[a_]).sum() + np.abs(K_[a_]).sum())
    assert signed(np.array([1.0, -1.0]), np.array([1.0, -1.0]), act) == 1.0                  # мутант «по суммам со знаком» даёт 1 вместо 0


def test_verdict_known_answers_order_and_boundaries():
    ok = dict(share_b=0.5, share_theta=0.5, rho_pk=0.0, r_c=0.1, rerun_share=0.0, div_share=0.0, sign_hold_0=0.9, sign_hold_1=0.9)
    assert M.verdict(ok) == (4, "π и C обучаются, изменение F устойчиво")
    assert M.verdict(dict(ok, share_b=0.19))[0] == 1 and "π не обучается" in M.verdict(dict(ok, share_b=0.19))[1]      # b̂ ≠ 0 менее чем в 20 % месяцев
    assert M.verdict(dict(ok, share_b=0.2))[0] == 4 and M.verdict(dict(ok, share_theta=0.19))[0] == 1 and "C не обучается" in M.verdict(dict(ok, share_theta=0.19))[1]
    assert M.verdict(dict(ok, share_b=0.1, rho_pk=-0.9, r_c=0.9))[0] == 1                                                  # п. 1 раньше п. 2
    assert M.verdict(dict(ok, rho_pk=-0.5, r_c=0.5))[0] == 2 and M.verdict(dict(ok, rho_pk=-0.49, r_c=0.9))[0] == 4 and M.verdict(dict(ok, rho_pk=-0.9, r_c=0.49))[0] == 4
    assert M.verdict(dict(ok, rho_pk=-0.9, r_c=0.9, rerun_share=0.5))[0] == 2                                             # п. 2 раньше п. 3
    assert M.verdict(dict(ok, rerun_share=0.0501))[0] == 3 and M.verdict(dict(ok, rerun_share=0.05))[0] == 4
    assert M.verdict(dict(ok, div_share=1 / 3))[0] == 3 and M.verdict(dict(ok, div_share=0.33))[0] == 4
    assert M.verdict(dict(ok, sign_hold_0=0.59, sign_hold_1=0.59))[0] == 3 and M.verdict(dict(ok, sign_hold_0=0.59, sign_hold_1=0.9))[0] == 4 and M.verdict(dict(ok, sign_hold_0=0.6, sign_hold_1=0.6))[0] == 4
    nan = float("nan")
    assert M.verdict(dict(ok, rho_pk=nan, r_c=nan, div_share=nan))[0] == 4                                                 # пропуск условия не срабатывает
    assert (M.TH["share_min"], M.TH["eps_b"], M.TH["rho"], M.TH["rc"], M.TH["dlnf"], M.TH["rerun_share"], M.TH["b_div"], M.TH["sign"], M.TH["div_months"]) == (0.2, 0.005, -0.5, 0.5, 0.01, 0.05, 0.5, 0.6, 1 / 3)


def test_summary_uses_eps_005_for_b_and_theta_known_answer_and_mutant_eps():
    mt = pd.DataFrame(dict(lam=[0.1] * 5, om_b_max=[0.004, 0.004, 0.006, 0.0, 0.01], dlnC_med=[0.0049, 0.005, 0.1, 0.0, 0.0], b_ptp_near=[0.6, 0.0, 0.0, 0.0, 0.0],
                           b_0=[1.0, 1.0, 1.0, -1.0, 1.0], b_1=[-1.0] * 5, n_distinct=[1] * 5))
    s = ST.summary(mt)
    assert s["share_b_nonzero"] == 0.4 and s["share_theta_nonzero"] == 0.4 and s["div_share"] == 0.2 and abs(s["sign_hold_0"] - 0.8) < 1e-15 and s["sign_hold_1"] == 1.0
    mp = pytest.MonkeyPatch()
    mp.setitem(M.TH, "eps_b", 0.001)
    try:
        assert ST.summary(mt)["share_b_nonzero"] == 0.8                                      # мутант-порог: «π обучается» там, где b̂ не существенно ≠ 0
    finally:
        mp.undo()
    assert ST.cluster_count([[0.0, 0.0], [0.005, 0.0], [1.0, 0.0]]) == 2


def test_honest_tables_pass_check_and_have_known_structure(tmp_path, box):
    tb = tables()
    files = write_tables(tmp_path, tb)
    box(files, tb)
    assert CP.check() == []
    d = tb["DECOMP"]
    assert len(d[d["item"] == "max_abs_resid"]) == 7 and (d[d["item"] == "max_abs_resid"]["value"] <= 1e-12).all()
    assert (d[d["item"] == "max_abs_parts_inactive"]["value"] == 0.0).all()
    w = d[(d["series"] == "S-B10") & (d["ref"] == "W5-G") & (d["item"] == "R_c")].iloc[0]
    assert w["n"] == N - N_INACT and w["first"] == str(mk_L()["x"]["t_plus"][N_INACT].date())          # меры — на активных датах, окно и n печатаются
    assert d[d["item"] == "max_abs_resid"]["n"].iloc[0] == N
    c = tb["COMP"]
    assert c[c["item"] == "COMP"]["value"].iloc[0] == 4 and set(c[c["kind"] == "condition"]["item"]) == {"share_b", "share_theta", "rho_pk", "r_c", "rerun_share", "div_share", "sign_hold_0", "sign_hold_1"}
    assert CP.rd(files["COMP"]).shape == c.shape and files["DECOMP"].read_text(encoding="utf-8").startswith("# " + CP.MARKS[0])


def test_mut_dropped_date_breaks_identity_caught(tmp_path, box, monkeypatch):
    real = M.parts

    def dropped(lnB, S, R):
        p = real(lnB, S, R)
        p["P"] = p["P"].copy()
        p["P"][20] = 0.0                                                                  # выброшенная дата в части π
        p["resid"] = p["delta"] - (p["P"] + p["K"] + p["Bt"])
        return p
    monkeypatch.setattr(M, "parts", dropped)
    bad_tb = tables()
    monkeypatch.undo()
    assert val(bad_tb["DECOMP"], "S-B10", "W5-G", "max_abs_resid") > 1e-6
    files = write_tables(tmp_path, bad_tb)
    box(files, bad_tb)                                                                    # и файл, и «пересчёт» — мутантные: ловит только тождество
    assert any("тождество 6.1" in b for b in CP.check())


def test_mut_wrong_reference_pi_breaks_identity_caught(tmp_path, box, monkeypatch):
    real = M.parts

    def wrong_ref(lnB, S, R):
        p = real(lnB, S, R)
        R2 = dict(R, pi=R["pi"] * 0.9)                                                    # π_ref ≠ x1.pi в части K, а в P — прежний
        mid = 0.5 * (S["lnC"] + R["lnC"]) - lnB
        p["K"] = 0.5 * (S["pi"] + R2["pi"]) * (S["lnC"] - R["lnC"])
        p["resid"] = p["delta"] - (p["P"] + p["K"] + p["Bt"])
        return p
    monkeypatch.setattr(M, "parts", wrong_ref)
    bad_tb = tables()
    monkeypatch.undo()
    assert val(bad_tb["DECOMP"], "S-B10", "S-RCK", "max_abs_resid") > 1e-6
    files = write_tables(tmp_path, bad_tb)
    box(files, bad_tb)
    assert any("тождество 6.1" in b for b in CP.check())


def test_mut_parts_not_zero_outside_active_dates_caught(tmp_path, box):
    bad_tb = tables(mk_L(leak_inactive=True))
    assert (bad_tb["DECOMP"][bad_tb["DECOMP"]["item"] == "max_abs_parts_inactive"]["value"] > 1e-3).all()
    files = write_tables(tmp_path, bad_tb)
    box(files, bad_tb)
    assert any("вне активных дат" in b for b in CP.check())


def test_mut_rho_pk_over_all_dates_and_r_c_signed_caught_by_recompute(tmp_path, box, monkeypatch):
    tb = tables()
    real_rho, real_rc = M.rho_pk, M.r_c
    monkeypatch.setattr(M, "rho_pk", lambda P, K, act, mon: real_rho(P, K, np.ones(len(P), bool), mon))             # ρ_PK по всем датам, включая неактивные нули
    mut1 = tables()
    monkeypatch.undo()
    assert val(mut1["DECOMP"], "S-B10", "W5-G", "rho_PK_dates") != val(tb["DECOMP"], "S-B10", "W5-G", "rho_PK_dates")
    f1 = write_tables(tmp_path / "a", mut1) if (tmp_path / "a").mkdir() is None else None
    box(f1, tb)
    assert any("≠ пересчёту" in b for b in CP.check())
    monkeypatch.setattr(M, "r_c", lambda P, K, act: 1.0 - abs(float((np.asarray(P)[act] + np.asarray(K)[act]).sum())) / float(np.abs(np.asarray(P)[act]).sum() + np.abs(np.asarray(K)[act]).sum()))   # по суммам со знаком
    mut2 = tables()
    monkeypatch.undo()
    assert val(mut2["DECOMP"], "S-B10", "W5-G", "R_c") != val(tb["DECOMP"], "S-B10", "W5-G", "R_c")
    (tmp_path / "b").mkdir()
    f2 = write_tables(tmp_path / "b", mut2)
    box(f2, tb)
    assert any("≠ пересчёту" in b for b in CP.check())


def test_mut_comp_from_text_or_hardcoded_threshold_caught(tmp_path, box, monkeypatch):
    low = tables(share_b=0.1)                                                             # правило: b̂ ≠ 0 менее чем в 20 % ⇒ код 1
    assert low["COMP"][low["COMP"]["item"] == "COMP"]["value"].iloc[0] == 1
    good = tables(share_b=0.5)
    tampered = {k: v.copy() for k, v in low.items()}                                      # вердикт «обучаются» вписан поверх условий (порог «в тексте»)
    c = tampered["COMP"]
    i = c.index[c["item"] == "COMP"][0]
    c.loc[i, "value"], c.loc[i, "text"] = 4.0, M.COMP_TEXT[4]
    files = write_tables(tmp_path, tampered)
    box(files, tampered)
    assert any("COMP в таблице ≠ выведенному" in b for b in CP.check())
    assert CP.verdict_of(low["COMP"])[0] == 1
    (tmp_path / "t").mkdir()
    f3 = write_tables(tmp_path / "t", good)
    monkeypatch.setitem(M.TH, "share_min", 0.1)                                           # порог изменён после записи таблиц
    box(f3, good)
    assert CP.check()
    monkeypatch.setitem(M.TH, "share_min", 0.2)
    (tmp_path / "u").mkdir()
    th = {k: v.copy() for k, v in good.items()}
    th["COMP"].loc[th["COMP"]["kind"] == "condition", "threshold"] = 0.1                  # порог в таблице ≠ TH
    f4 = write_tables(tmp_path / "u", th)
    box(f4, th)
    assert any("порог в таблице ≠ TH" in b for b in CP.check())
    s = ST.summary(pd.DataFrame(dict(lam=[0.1] * 5, om_b_max=[0.006, 0, 0, 0, 0], dlnC_med=[0.1] * 5, b_ptp_near=[0.0] * 5, b_0=[1.0] * 5, b_1=[1.0] * 5, n_distinct=[1] * 5)))
    assert s["share_b_nonzero"] == 0.2 and M.verdict(dict(share_b=0.1, share_theta=0.9, rho_pk=0.0, r_c=0.0, rerun_share=0.0, div_share=0.0, sign_hold_0=1.0, sign_hold_1=1.0))[0] == 1


def test_mut_check_that_writes_or_wrong_marks_or_wrong_pair_count_caught(tmp_path, box):
    tb = tables()
    files = write_tables(tmp_path, tb)
    box(files, tb)
    assert CP.check() == []
    t = files["COMP"].read_text(encoding="utf-8").split("\n", 1)[1]
    files["COMP"].write_text("без пометки\n" + t, encoding="utf-8")                      # пометка разд. 8 — первой строкой
    assert any("нет пометки" in b for b in CP.check())
    files["COMP"].write_text(CP._csv(tb["COMP"]), encoding="utf-8")
    short = {k: v.copy() for k, v in tb.items()}
    short["DECOMP"] = short["DECOMP"][~((short["DECOMP"]["series"] == "S-B10S") & (short["DECOMP"]["ref"] == "S-RCK") & (short["DECOMP"]["item"] == "max_abs_resid"))].reset_index(drop=True)
    files2 = write_tables(tmp_path / "s", short) if (tmp_path / "s").mkdir() is None else None
    box(files2, short)
    assert any("пар рядов" in b for b in CP.check())
    files["COMP"].unlink()
    box(files, tb)
    assert any("нет S_B10_COMP.csv" in b for b in CP.check())
