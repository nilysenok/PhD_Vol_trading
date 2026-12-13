"""AC-TUNE-T, тестировщик: правило Н.3 и производные `ac_tune.derive` (S_AC_SPEC разд. 5.7; GATES_AC N.G1). Известные ответы выписаны здесь независимо (numpy, не код автора).
Н.3: ŝd = max(с. о. share_new(AM; F_Б) на S-mem′ и S-int′, ddof = 1, знаменатель ḡ_full), R — наименьшее из {16; 32; 64; 96} с 1,645·ŝd/√R ≤ 0,075, нет — 96 и пометка.
Контроль силы (№ 184): случаи подобраны так, что ddof = 0, знаменатель ḡ_A / 1, старая процедура вместо новой, F_fr вместо F, уровень А вместо Б, S-weak′ или S-null′ в ŝd, R по прохождению меняют ответ.
Реальные данные не читаются (кроме объявленных констант), ничего не пишется (класс № 145)."""
import ast
import math

import numpy as np
import pytest

import s18_ac_syn_helpers as H


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def ref_R(sd: float):
    for R in (16, 32, 64, 96):
        if 1.645 * sd / math.sqrt(R) <= 0.075:
            return R, False
    return 96, True


def build(A, B, *, noise=0.0):
    """share_new(mem, Б) = 0,2 + A·u, share_new(int, Б) = 0,25 + B·u′ (с. о. ровно A, B); отвлекающие меры (уровень А, F_fr, старая) — с большим разбросом `noise`."""
    um, ui, uo = H.unit(16, 1), H.unit(16, 3), H.unit(16, 4)
    main = {"mem": 0.2 + A * um, "int": 0.25 + B * ui}

    def sh(scen, r, lv, proc, m):
        if lv == "B" and proc == "new" and m == "e":
            return main[scen][r]
        return 0.1 + (noise or 0.3) * uo[r] * (1.0 + (scen == "int"))
    return H.make_F(sh), main


def derived(A, B, **kw):
    F, main = build(A, B, **kw)
    return H.table(H.tune().derive(F, H.GD)), main


@pytest.mark.parametrize("sd,want", [(0.12, (16, False)), (0.1823, (16, False)), (0.1824, (32, False)), (0.3647, (64, False)), (0.3648, (96, False)),
                                     (0.4467, (96, False)), (0.4468, (96, True)), (0.0, (16, False)), (0.9, (96, True))])
def test_pick_R_known_answers_and_boundaries(sd, want):
    assert H.tune().pick_R(sd) == want == ref_R(sd)


def test_declared_constants():
    T = H.tune()
    assert (T.AT.Z, T.AT.THR, T.AT.GRID, T.NREP) == (1.645, 0.075, (16, 32, 64, 96), 16)
    assert (T.SCENS, T.KINDS, T.PROCS, T.LEVELS, T.SEEDS) == (("mem", "int", "null"), ("AM", "AMT"), ("old", "new"), ("A", "B"), [20261114, 271, 1])


def test_sd_hat_is_max_of_ddof1_sd_new_level_B_and_R_follows_rule():
    for A, B in [(0.1, 0.12), (0.2, 0.1), (0.1, 0.3), (0.3, 0.4), (0.5, 0.45), (0.35, 0.05)]:
        t, main = derived(A, B)
        assert t["N3.sd_mem"] == pytest.approx(main["mem"].std(ddof=1), rel=1e-10) == pytest.approx(A, rel=1e-10)
        assert t["N3.sd_int"] == pytest.approx(main["int"].std(ddof=1), rel=1e-10) == pytest.approx(B, rel=1e-10)
        assert t["N3.sd_hat"] == pytest.approx(max(A, B), rel=1e-10)
        R, flag = ref_R(max(A, B))
        assert (t["N3.R"], t["N3.flag_high_spread"]) == (R, float(flag))


def test_all_values_of_R_and_flag_are_reached_by_derive():
    seen = {(lambda t: (t["N3.R"], t["N3.flag_high_spread"]))(derived(a, b)[0]) for a, b in [(0.1, 0.12), (0.2, 0.1), (0.1, 0.3), (0.3, 0.4), (0.5, 0.45)]}
    assert seen == {(16.0, 0.0), (32.0, 0.0), (64.0, 0.0), (96.0, 0.0), (96.0, 1.0)}


def test_ddof1_not_ddof0_decides_the_flag():
    t, _ = derived(0.2, 0.4468)          # ddof = 1: 0,4468 → «разброс выше расчётного»; ddof = 0 дал бы 0,4325 → флага нет
    assert t["N3.flag_high_spread"] == 1.0 and np.std(H.unit(16, 3) * 0.4468) < 0.4468 * 0.97


def test_distractors_do_not_enter_sd_hat_level_A_Ffr_old_null_and_weak():
    base, _ = derived(0.2, 0.1)
    for noise in (0.0, 5.0):             # разброс отвлекающих мер (А, F_fr, старая) в 25 раз больше — ŝd и R те же
        t, _ = derived(0.2, 0.1, noise=noise)
        assert (t["N3.sd_hat"], t["N3.R"]) == (base["N3.sd_hat"], base["N3.R"]) and t["N3.R"] == 32.0
    F, main = build(0.2, 0.1)
    uw = H.unit(16, 2)
    for r in range(16):                  # AC-M26: S-weak′ с огромным разбросом — Н.3 его не читает
        F[("weak", r)] = {k: v * (1 + 50 * uw[r]) for k, v in F[("mem", r)].items()}
    T = H.tune()
    gd = dict(H.GD)
    gd[("weak", "B")] = gd[("weak", "A")] = 0.001
    t = H.table(T.derive(F, gd))
    assert (t["N3.sd_hat"], t["N3.R"]) == (base["N3.sd_hat"], base["N3.R"]) and not any("weak" in k for k in t)
    assert "weak" not in T.SCENS and "weak" not in "".join(map(str, T.SCENS))


def test_denominator_is_g_full_from_OR_not_gA_not_one_and_scales_inverse():
    F, _ = build(0.2, 0.1)
    T = H.tune()
    t1 = H.table(T.derive(F, H.GD))
    gd2 = dict(H.GD)
    gd2[("mem", "B")] *= 2.0              # ḡ_full вдвое больше при тех же e: доли и их с. о. вдвое меньше
    t2 = H.table(T.derive(F, gd2))
    assert t2["N3.sd_mem"] == pytest.approx(t1["N3.sd_mem"] / 2, rel=1e-10)
    gd3 = dict(H.GD)
    gd3[("mem", "A")] *= 3.0              # ḡ_A на ŝd не влияет, на диагностику уровня А — влияет
    t3 = H.table(T.derive(F, gd3))
    assert t3["N3.sd_mem"] == t1["N3.sd_mem"] and t3["N4.mem.A.new.share_F"] == pytest.approx(t1["N4.mem.A.new.share_F"] / 3, rel=1e-10)


def test_N4_known_answers_levels_A_and_B_F_and_Ffr_and_null_cost():
    F, main = build(0.2, 0.1)
    t = H.table(H.tune().derive(F, H.GD))
    assert t["N4.mem.B.new.share_F"] == pytest.approx(main["mem"].mean(), rel=1e-10)
    assert t["N4.int.B.new.share_F"] == pytest.approx(main["int"].mean(), rel=1e-10)
    assert t["N4.null.B.cost_e_new_minus_old.AM"] == pytest.approx(0.01) == pytest.approx(t["N4.null.A.cost_e_new_minus_old.AMT"])
    want_A = np.mean([(F[("mem", r)]["e.A.AMT.old"] - F[("mem", r)]["e.A.AM.old"]) / H.GD[("mem", "A")] for r in range(16)])
    assert t["N4.mem.A.old.share_F"] == pytest.approx(want_A, rel=1e-10)
    assert t["N4.mem.B.new.share_Ffr"] != t["N4.mem.B.new.share_F"] and t["N4.mem.A.new.share_F"] != t["N4.mem.B.new.share_F"]
    assert t["N4.mem.tf.B.AM"] == pytest.approx(0.2) and t["N4.int.gam_c.A.AMT"] == pytest.approx(0.5)


def test_N1_counts_sum_over_all_scenarios_and_repeats_and_statuses():
    F, _ = build(0.2, 0.1)
    rows = H.tune().derive(F, H.GD)
    t, st = H.table(rows), {k: s for k, _, s in rows}
    assert (t["N1.months"], t["N1.ties"], t["N1.changed"]) == (480.0, 96.0, 48.0)
    assert st["N1.months"] == "технический" and st["N3.R"] == "правило" and st["N4.mem.B.new.share_F"] == "диагностика"


def test_derive_requires_16_repeats_and_ignores_extra_ones():
    F, _ = build(0.2, 0.1)
    G = {k: v for k, v in F.items() if k[1] < 15}
    with pytest.raises(KeyError):
        H.tune().derive(G, H.GD)
    F[("mem", 16)] = dict(F[("mem", 0)])          # 17-й повтор не входит (16 объявлено)
    assert H.table(H.tune().derive(F, H.GD))["N3.sd_mem"] == pytest.approx(0.2)


def test_R_does_not_depend_on_pass_of_anything_and_source_never_mentions_validation():
    src = (H.ROOT / "models_v2/s18/ac_tune.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    names = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert "valid" not in names and "weak" not in names and "rob" not in names           # AC-M7, AC-M26: ни проверочный набор, ни S-weak′, ни S-rob′
    assert [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "z_of"] == []
    assert "ddof=1" in src and "pick_R(sh)" in src


def test_denoms_refusals_and_values():
    import json
    T = H.tune()
    cp = json.loads(H.CKPT.read_text(encoding="utf-8"))
    gd = T.denoms(cp)
    assert gd[("mem", "B")] == cp["S.AC.OR"]["g_full"]["mem"] and gd[("int", "A")] == cp["S.AC.OR"]["g_A"]["int"]
    for mut in (lambda o: o.update(verdict="не годен"), lambda o: o.update(reps=8), lambda o: o.update(seeds=[20261114, 271, 2]), lambda o: o["attempts"].update(mem=["mem", "mem_k0.25"])):
        c = json.loads(json.dumps(cp))
        mut(c["S.AC.OR"])
        with pytest.raises(SystemExit):
            T.denoms(c)
    with pytest.raises(SystemExit):
        T.denoms({})
