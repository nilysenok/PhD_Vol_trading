"""KT, G1–G3: настоящий `compute` на синтетике 2198 дат — известный ответ по независимым оракулам (σ HAC по выборке, база процента, n для 0,80, горизонт «наименьшее кратное 50 с мощностью ≥ 0,80»).
Мутанты: 0,03 → 0,3, база процента, σ по всем датам вместо активных, z двусторонний, кратность 50, A, β."""
import math

import numpy as np

import s18_dre_power_helpers as H
from s18_dre_power_fix import synth  # noqa: F401

P = H.P
Z95, Z80 = H.Phiinv(0.95), H.Phiinv(0.80)


def test_compute_known_answers_against_independent_oracles(synth):  # noqa: F811
    res, L, tp, act = synth
    df = res["df"]
    c, base = H.columns_oracle(L)
    assert not df["key"].duplicated().any()
    mk = {"act": act, "all": np.ones(len(tp), bool), "act_noday": act & (tp != P.DAY), "all_noday": tp != P.DAY}
    assert [int(H.val(df, "sigma", s, "H1", "n", None, int(m.sum()))) for s, m in mk.items()] == [1549, 2198, 1548, 2197]
    for s, m in mk.items():
        n = int(m.sum())
        for k in P.COLS:
            s2, lag = H.nw_var(c[k][m])
            q = float(base[k][m].mean())
            assert abs(H.val(df, "sigma", s, k, "sigma_lr", None, n) - math.sqrt(s2)) < 1e-12                       # σ — по выборке s, а не по всем датам
            assert abs(H.val(df, "sigma", s, k, "q_base", None, n) - q) < 1e-12 and H.val(df, "sigma", s, k, "lag", None, n) == lag
            for nn in (100, 500, 1500):
                assert abs(H.val(df, "hw_pct", s, k, "", None, nn) - 100 * Z95 * math.sqrt(s2) / math.sqrt(nn) / q) < 1e-9           # полуширина: база — своя колонка
            if k in ("H1", "H2"):
                eff = P.EFF["decl"][0 if k == "H1" else 1]
                mu = -eff / 100 * q
                a = 0.05 if k == "H1" else 0.025
                assert H.val(df, "n_req", s, k, "decl", a, 0) == math.ceil(((H.Phiinv(1 - a) + Z80) * math.sqrt(s2) / abs(mu)) ** 2)
        s2, _ = H.nw_var(c["Gavg"][m])
        q = float(base["Gavg"][m].mean())
        assert H.val(df, "n_req", s, "Gminus_avg", "A0.85", 0.05, 0) == math.ceil(((Z95 + Z80) * math.sqrt(s2) / abs((0.0085 - 0.03) * q)) ** 2)     # «цель не достигнута»: |A − 3 п.п.| · Q
        s1, _ = H.nw_var(c["H1"][m])
        for b in ("K2", "K3"):
            assert abs(H.val(df, "hw_A", s, "A_" + b, "", None, 500) - 100 * Z95 * math.sqrt(s1) / math.sqrt(500) / float(base["G" + b][m].mean())) < 1e-9


def test_horizon_rule_multiple_of_50_power_080_both_ways(synth):  # noqa: F811
    res, L, tp, act = synth
    df, nh = res["df"], res["nh"]
    assert nh % 50 == 0 and nh == int(H.val(df, "horizon", "act", "Gminus_avg", "main:N_H", 0.05, 0))
    c, base = H.columns_oracle(L)
    s2, _ = H.nw_var(c["Gavg"][act])
    mu = abs((0.0085 - 0.03) * float(base["Gavg"][act].mean()))
    na = math.ceil(((Z95 + Z80) * math.sqrt(s2) / mu) ** 2)
    assert int(H.val(df, "horizon", "act", "Gminus_avg", "main:n_analytic", 0.05, 0)) == na and nh >= math.ceil(na / 50) * 50
    assert H.Phi(mu * math.sqrt(nh) / math.sqrt(s2) - Z95) >= 0.80                                                  # аналитически
    assert H.val(df, "horizon", "act", "Gminus_avg", "main:sim_power_at_N_H", 0.05, 0) >= 0.80                       # моделированием
    assert H.val(df, "horizon", "act", "Gminus_avg", "main:years_at_N_H", 0.05, 0) > 0 and nh != 1150
    for var, smp in (("noday", "act_noday"), ("all", "all")):                                                          # остальные варианты — на своих выборках
        m = act & (tp != P.DAY) if smp == "act_noday" else np.ones(len(tp), bool)
        v2, _ = H.nw_var(c["Gavg"][m])
        mu2 = abs((0.0085 - 0.03) * float(base["Gavg"][m].mean()))
        assert int(H.val(df, "horizon", smp, "Gminus_avg", var + ":n_analytic", 0.05, 0)) == math.ceil(((Z95 + Z80) * math.sqrt(v2) / mu2) ** 2)
        assert int(H.val(df, "horizon", smp, "Gminus_avg", var + ":N_H", 0.05, 0)) % 50 == 0
    nb = min(math.ceil(((H.Phiinv(0.975) + Z80) * math.sqrt(H.nw_var(c["G" + b][act])[0]) / abs((0.0085 - 0.03) * float(base["G" + b][act].mean()))) ** 2) for b in ("K2", "K3"))
    assert int(H.val(df, "horizon", "act", "Gminus_bonf", "bonf:n_analytic", 0.025, 0)) == nb                           # объявленный вариант: по b при 0,025, решение «хотя бы для одного b»
