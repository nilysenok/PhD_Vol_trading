"""W12-AG `wag-pos-fix-1`, тестировщик: проверки условия (5) — формула доли и правило усреднения (известные ответы, мои числа), `lower90`, наборы seeds; принимают модуль `w` (честный или мутант).
Известный ответ: q̄_e 0,25, q̄_AG 0,23, q̄_* 0,18, ḡ ключа 0,04 -> доля 0,5; по повтору было бы 0,2667, со знаменателем проверочного набора 0,2857. Тестов в файле нет."""
import numpy as np
from scipy import stats


def fake_q(qe, qa, qst, sd=0.5) -> dict:
    return dict(q={"F_e": qe, "F_AG": qa, "F_star": qst, "F_fr": qa}, sd_ratio=sd, e={"F_e": qe, "F_AG": qa}, fin=True, act_eq=True, seed=0, r2_shape=0.0, iters=1, months_a=1)


def chk_share(w) -> None:
    qs = [fake_q(0.20, 0.19, 0.15), fake_q(0.30, 0.27, 0.21)]
    r = w.nz(qs, 0.04)
    assert abs(r["share"] - 0.5) <= 1e-12, "доля: средние QLIKE по повторам затем отношение, знаменатель — ḡ ключа"
    assert abs(r["g_bar_valid"] - 0.07) <= 1e-12 and abs(r["g_bar_tune"] - 0.04) <= 1e-15
    assert abs(r["share"] - 0.2667) > 1e-3 and abs(r["share"] - 0.2857) > 1e-3
    assert r["nz_ok"] is True
    r2 = w.nz(qs, 0.04 * 2.0)
    assert abs(r2["share"] - 0.25) <= 1e-12 and r2["nz_ok"] is False
    assert w.nz([fake_q(0.2, 0.21, 0.19)], -0.01)["nz_ok"] is False           # доля +1, но выпуск хуже базы
    b = w.nz([fake_q(0.5, 0.25, 0.1)], 0.625)                                   # 0,25/0,625 = 0,4 точно: граница «≥ 0,40» включена
    assert b["share"] == 0.4 and b["nz_ok"] is True
    assert w.nz([fake_q(0.5, 0.25, 0.1)], 0.626)["nz_ok"] is False
    s = w.nz([fake_q(0.2, 0.19, 0.15, sd=0.1), fake_q(0.3, 0.27, 0.21, sd=0.9)], 0.04)
    assert s["sd_ratio_min"] == 0.1 and s["sh0_ok"] is False
    assert w.nz([fake_q(0.2, 0.19, 0.15, sd=0.25)], 0.04)["sh0_ok"] is True
    assert w.share([0.2, 0.3], [0.19, 0.27], 0.04) == w.share([0.3, 0.2], [0.27, 0.19], 0.04)
    r3 = w.nz([fake_q(0.2, 0.19, 0.15), fake_q(0.3, 0.27, 0.2), fake_q(0.7, 0.6, 0.5)], 0.1)       # среднее по повторам (не медиана): (1,2/3 − 1,06/3)/0,1
    assert abs(r3["share"] - 0.14 / 0.3) <= 1e-12 and abs(r3["q_e"] - 0.4) <= 1e-12
    for g in (0.01, 0.04, 0.2):
        assert abs(w.share([0.25], [0.23], g) - 0.02 / g) <= 1e-12


def chk_lower90(w) -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(w.lower90(x) - (3.0 - stats.t.ppf(0.95, 4) * x.std(ddof=1) / np.sqrt(5))) <= 1e-12
    assert w.lower90(np.array([0.1, -0.3, 0.2, -0.1])) < 0
    assert w.lower90(np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def chk_seed_sets(w) -> None:
    got = [w.seed_set(s) for s in (98000, 98199, 98200, 98299, 98300, 98399, 98500, 98999)]
    assert got == ["dev", "dev", "proverka", "proverka", "tune", "tune", "valid", "valid"]
    for s in (97999, 98400, 98450, 98499, 99000, 63100, 73200):
        try:
            w.seed_set(s)
        except SystemExit:
            continue
        raise AssertionError("seed_set(%d) не отказал" % s)
