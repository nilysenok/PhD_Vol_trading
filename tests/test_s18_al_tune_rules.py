"""AL-TUNE-T, тестировщик: правила Н.2 и Н.3 `al_tune.derive`, `pick_R` (S_AL_SPEC разд. 5.5; GATES_AL N.G2). Известные ответы выписаны здесь независимо (numpy, не код автора).
Н.2: d_r = share_new − share_old на S-mem, d̄ > 0 ∧ нижняя граница 90 % (t_{0,95;15} = 1,753) > 0. Н.3: ŝd = max(с. о. share_new на S-mem и S-int, ddof = 1),
R — наименьшее из {16; 32; 64; 96} с 1,645·ŝd/√R ≤ 0,075, нет — 96 и пометка. Контроль силы (№ 184): случаи подобраны так, что подмена t (2,131), ddof, max→min, старой процедуры
вместо новой, F_fr вместо F, знака разности или R по прохождению меняют ответ. Реальные данные не читаются, ничего не пишется (класс № 145)."""
import math

import numpy as np
import pytest

import test_s18_al_tune_h as TH
from test_s18_al_tune_h import unit

THR, Z = 0.075, 1.645


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    TH.reset()


def ref_R(sd: float):
    for R in (16, 32, 64, 96):
        if Z * sd / math.sqrt(R) <= THR:
            return R, False
    return 96, True


def build(A, B, dmean, dsd, *, sd_old=0.5):
    """share_new(mem) = 0.2 + A·u, share_new(int) = 0.25 + B·u'; share_old(mem) = new − d, d = dmean + dsd·u''; old(int) — отвлекающий ряд."""
    um, ui, ud, uo = unit(16, 1), unit(16, 3), unit(16, 2), unit(16, 4)
    new = {"mem": 0.2 + A * um, "int": 0.25 + B * ui}
    d = dmean + dsd * ud
    old = {"mem": new["mem"] - d, "int": 0.1 + sd_old * uo}

    def sh(scen, r, proc):
        return (new if proc == "new" else old)[scen][r]
    return TH.make_F(sh), new, old, d


def derived(A, B, dmean, dsd):
    F, new, old, d = build(A, B, dmean, dsd)
    return TH.table(TH.T().derive(F)), new, old, d


@pytest.mark.parametrize("sd,want", [(0.12, (16, False)), (0.19, (32, False)), (0.3, (64, False)), (0.4, (96, False)), (0.45, (96, True)), (0.0, (16, False)), (0.18, (16, False))])
def test_pick_R_known_answers(sd, want):
    assert TH.T().pick_R(sd) == want == ref_R(sd)


def test_declared_constants_and_defaults():
    T = TH.T()
    assert (T.Z, T.THR, T.T95, T.GRID, T.NREP) == (1.645, 0.075, 1.753, (16, 32, 64, 96), 16)
    assert (T.PROCS, T.KINDS, T.SCENS) == (("old", "new"), ("AM", "AMT"), ("mem", "int", "null"))
    assert abs(1.753 - 1.7531) < 1e-3 and T.T95 < 2.131          # 90 % двусторонний при 15 ст. св., а не 95 %


@pytest.mark.parametrize("A,B", [(0.1, 0.12), (0.2, 0.1), (0.1, 0.3), (0.3, 0.4), (0.5, 0.45), (0.35, 0.05)])
def test_N3_sd_hat_is_max_of_sd_new_ddof1_and_R_follows_rule(A, B):
    t, new, _, _ = derived(A, B, 0.1, 0.2)
    sd_m, sd_i = new["mem"].std(ddof=1), new["int"].std(ddof=1)
    assert t["N3.sd_mem"] == pytest.approx(sd_m, rel=1e-12) and t["N3.sd_int"] == pytest.approx(sd_i, rel=1e-12)
    assert t["N3.sd_hat"] == pytest.approx(max(sd_m, sd_i), rel=1e-12)
    R, flag = ref_R(max(sd_m, sd_i))
    assert (t["N3.R"], t["N3.flag_high_spread"]) == (R, float(flag))
    assert (sd_m, sd_i) == (pytest.approx(A), pytest.approx(B))      # ddof = 1: с. о. ряда unit равно 1


def test_N3_all_four_values_of_R_and_flag_are_reached():
    seen = {(ref_R(max(a, b))) for a, b in [(0.1, 0.12), (0.2, 0.1), (0.1, 0.3), (0.3, 0.4), (0.5, 0.45)]}
    assert seen == {(16, False), (32, False), (64, False), (96, False), (96, True)}


def test_N3_R_does_not_depend_on_n2_outcome_and_old_shares():
    t1, *_ = derived(0.2, 0.1, 0.15, 0.1)        # Н.2 пройдена
    t2, *_ = derived(0.2, 0.1, -0.15, 0.1)       # Н.2 не пройдена (разность с обратным знаком)
    F, _, _, _ = build(0.2, 0.1, 0.1, 0.2, sd_old=3.0)
    t3 = TH.table(TH.T().derive(F))
    assert t1["N2.pass"] == 1.0 and t2["N2.pass"] == 0.0
    assert t1["N3.R"] == t2["N3.R"] == t3["N3.R"] == 32 and t1["N3.sd_hat"] == t2["N3.sd_hat"]


def test_N2_interval_t_1753_known_answer_and_pass():
    t, _, _, d = derived(0.2, 0.1, 0.1, 0.2)
    db, sd = d.mean(), d.std(ddof=1)
    assert (db, sd) == (pytest.approx(0.1), pytest.approx(0.2))
    lo, hi = db - 1.753 * sd / 4.0, db + 1.753 * sd / 4.0
    assert t["N2.d_bar"] == pytest.approx(db, rel=1e-12) and t["N2.sd"] == pytest.approx(sd, rel=1e-12)
    assert t["N2.lo"] == pytest.approx(lo, rel=1e-12) and t["N2.hi"] == pytest.approx(hi, rel=1e-12)
    assert 0.0 < lo < 0.0124 and db - 2.131 * sd / 4.0 < 0.0       # t = 2,131 (95 % двусторонний) дал бы «не пройдено»
    assert t["N2.pass"] == 1.0


@pytest.mark.parametrize("dmean,dsd,want", [(0.1, 0.23, 0.0), (0.1, 0.2, 1.0), (-0.1, 0.2, 0.0), (0.0, 0.05, 0.0), (0.4, 0.2, 1.0), (0.05, 0.05, 1.0)])
def test_N2_pass_requires_positive_mean_and_positive_lower_bound(dmean, dsd, want):
    t, *_ = derived(0.2, 0.1, dmean, dsd)
    lo = dmean - 1.753 * dsd / 4.0
    assert t["N2.pass"] == want == float(dmean > 0 and lo > 0)


def test_N2_sign_is_new_minus_old_and_is_measured_on_mem_only():
    t, _, _, _ = derived(0.2, 0.1, 0.12, 0.05)
    assert t["N2.d_bar"] == pytest.approx(0.12)                     # новая − старая, не наоборот
    F, *_ = build(0.2, 0.1, 0.12, 0.05)
    for r in range(16):                                              # S-int: обратная разность — на Н.2 не влияет
        F[("int", r)]["e.AMT.new"] -= 0.5
    assert TH.table(TH.T().derive(F))["N2.d_bar"] == pytest.approx(0.12)


def test_share_is_measured_at_level_F_not_Ffr_not_Q_and_divided_by_gs():
    F, new, old, _ = build(0.2, 0.1, 0.1, 0.2)
    T = TH.T()
    assert T.share(F, "mem", 3, "new") == pytest.approx(new["mem"][3], rel=1e-12)
    assert T.share(F, "int", 3, "old") == pytest.approx(old["int"][3], rel=1e-12)
    assert T.share(F, "mem", 3, "new", "efr") == pytest.approx(new["mem"][3] + 0.7, rel=1e-12)
    assert T.share(F, "mem", 3, "new", "q") == pytest.approx(new["mem"][3] - 0.4, rel=1e-12)
    t = TH.table(T.derive(F))
    assert t["N4.mem.new.share_F"] == pytest.approx(new["mem"].mean()) and t["N4.mem.new.share_Ffr"] == pytest.approx(new["mem"].mean() + 0.7)
    assert t["N4.int.old.share_Q"] == pytest.approx(old["int"].mean() - 0.4)


def test_N4_null_cost_and_N1_counts_are_diagnostics_from_numbers():
    t, *_ = derived(0.2, 0.1, 0.1, 0.2)
    assert t["N4.null.cost_e_new_minus_old.AM"] == pytest.approx(0.01) and t["N4.null.cost_e_new_minus_old.AMT"] == pytest.approx(0.01)
    assert (t["N1.months"], t["N1.ties"], t["N1.changed"]) == (480.0, 96.0, 48.0)
    assert t["N4.mem.tf.AM"] == pytest.approx(0.2) and t["N4.int.gam_c.AMT"] == pytest.approx(0.5)


def test_derive_uses_exactly_16_repeats_with_t_for_15_df():
    F, *_ = build(0.2, 0.1, 0.1, 0.2)
    for k in [k for k in F if k[1] >= 15]:                          # 16-й повтор убран: 15 повторов дадут другой d̄ — функция обязана требовать 16
        del F[k]
    with pytest.raises(KeyError):
        TH.T().derive(F)


def test_statuses_follow_the_declared_roles():
    F, *_ = build(0.2, 0.1, 0.1, 0.2)
    st = {k: s for k, _, s in TH.T().derive(F)}
    assert st["N1.months"] == "технический" and st["N2.pass"] == "условие перехода" and st["N3.R"] == "правило"
    assert st["N4.mem.new.share_F"] == "диагностика"
