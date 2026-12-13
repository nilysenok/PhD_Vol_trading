"""S-TA-EVAL, тестировщик: числовые мутации оценки (TA-M9 и темы листа): Холм N = числу строк / максимум по `S.*.registered` (№ 103, № 178) / m ≠ 10; знак Δ (№ 125); база Δ не S-RCK; обрезка дат; QLIKE как среднее годовых (№ 160);
Σ вкладов лет ≠ Δ; DX-LVL по всей выборке / по месяцу года без года / с β ≠ замороженного (разд. 6.1); У5-S без исключения лучшего периода. Мутант (копия исходника с заменой, monkeypatch) считает на подставном мире → свой независимый
счёт `own_problems` (tests/ta_eval_world.py) обязан дать замечание нужного рода; на честном коде замечаний нет. Ключ, `--check`, подмена числа в CSV — test_s18_ta_eval_key.py; TA-DEC и «подтверждено» — test_s18_ta_eval_dec.py."""
import hashlib

import numpy as np
import pytest

import ta_eval_world as W
from models_v2.s18 import ta_eval as E
from models_v2.s18 import ta_eval_cfg as C


@pytest.fixture(scope="module", autouse=True)
def real_untouched():
    before = W.real_state()
    yield
    assert W.real_state() == before


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    w = W.build(tmp_path_factory.mktemp("ta_mut"), mp)
    mp.undo()
    return w


def _recount(w, mp, tmp_path, mod, pairs):
    W.activate(w, mp)
    W.mutate(mp, mod, pairs, tmp_path)
    inp = E.load_inputs(**W.kw(w))
    return inp, W.own_problems(E.compute(inp), inp, w)


def test_honest_recount_is_clean(world, monkeypatch):
    W.activate(world, monkeypatch)
    inp = E.load_inputs(**W.kw(world))
    assert (inp["N"], inp["N_wide"]) == (877, 3459)                  # свой ключ S.TA.registered, не максимум (у S.IV.registered n = 900)
    assert W.own_problems(E.compute(inp), inp, world) == []


def test_mutation_harness_is_neutral(world, monkeypatch, tmp_path):     # контроль: «мутант» с заменой на себя даёт 0 замечаний — ловит именно подмена, а не обвязка
    _, bad = _recount(world, monkeypatch, tmp_path, "ta_eval_tab", [("S.holm_n(p, N), S.holm_n(p, N_wide)", "S.holm_n(p, N), S.holm_n(p, N_wide)")])
    assert bad == []


T_, G_ = "ta_eval_tab", "ta_eval_gd"
Q = "q = {k: float(ls[k].mean()) for k in F}"
LV = 'm = lt.groupby(di.year.to_numpy() * 100 + di.month.to_numpy()).transform("mean").to_numpy()'
MUT = [("holm_n_equals_rows", T_, [("S.holm_n(p, N), S.holm_n(p, N_wide)", "S.holm_n(p, len(p)), S.holm_n(p, len(p))")], "Холм"),
       ("holm_m_not_10", T_, [("S.holm_n(p, C.M_FAMILY)", "S.holm_n(p, 11)")], "Холм"),         # m = 9 код автора отвергает сам (ValueError), m = 11 — тихая подмена
       ("table_delta_sign", T_, [("100.0 * (q[k] - q[b]) / q[b]", "100.0 * (q[b] - q[k]) / q[b]")], "знак/база"),
       ("table_delta_not_from_base_level", T_, [("100.0 * (q[k] - q[b]) / q[b]", "100.0 * (q[k] - q[b]) / q[k]")], "знак/база"),
       ("dec_delta_not_from_base_level", G_, [("return 100.0 * (q[TA] - q[b]) / q[b]", "return 100.0 * (q[TA] - q[b]) / q[TA]")], "в DEC"),
       ("dec_delta_sign", G_, [("return 100.0 * (q[TA] - q[b]) / q[b]", "return 100.0 * (q[b] - q[TA]) / q[b]")], "в DEC"),
       ("dates_cut_in_qlike", T_, [(Q, "q = {k: float(ls[k][50:].mean()) for k in F}")], "qlike"),
       ("dates_cut_in_main_stats", T_, [("y, allm, rows, idx = tp.year.to_numpy(), np.ones(len(tp), bool), [], S.idx_for(len(tp))", "y, allm, rows, idx = tp.year.to_numpy(), np.arange(len(tp)) >= 50, [], S.idx_for(len(tp))")], "n ≠ 2198"),
       ("qlike_mean_of_annual_means", T_, [(Q, "q = {k: float(pd.Series(ls[k]).groupby(tp.year.to_numpy()).mean().mean()) for k in F}")], "qlike"),
       ("years_sum_not_delta", "a_eval_yr", [("mk, rows = T5.masks(tp), []", "mk, rows = {p: m for p, m in T5.masks(tp).items() if p != '2019'}, []")], "Σ вкладов"),
       ("lvl_whole_sample_not_month", "ta_eval_cfg", [(LV, "m = np.full(len(lt), float(lt.mean()))")], "DX-LVL"),
       ("lvl_month_of_year_without_year", "ta_eval_cfg", [(LV, 'm = lt.groupby(di.month.to_numpy()).transform("mean").to_numpy()')], "DX-LVL"),
       ("lvl_beta_not_frozen", "ta_eval_cfg", [("expit(logit(pr) + m), inp)", "expit(logit(pr) + m), dict(inp, beta=np.zeros(len(pr))))")], "DX-LVL"),
       ("lvl_shift_ln_f_instead_of_logit_pi", "ta_eval_cfg", [("expit(logit(pr) + m), inp)", "expit(logit(pr)), inp) * np.exp(m * 0.1)")], "DX-LVL"),
       ("n_max_over_registered_keys", "ta_eval_cfg", [('    own = json.loads(Path(ckpt).read_text(encoding="utf-8")).get(REG)', '    _c = json.loads(Path(ckpt).read_text(encoding="utf-8"))\n    own = max((v for k_, v in _c.items() if k_.endswith(".registered")), key=lambda v: v["n"])')], "Холм")]


@pytest.mark.parametrize("nm,mod,pairs,key", MUT, ids=[m[0] for m in MUT])
def test_number_mutation_caught(world, monkeypatch, tmp_path, nm, mod, pairs, key):
    inp, bad = _recount(world, monkeypatch, tmp_path, mod, pairs)
    assert any(key in b for b in bad), (nm, bad[:3])
    if nm == "n_max_over_registered_keys":
        assert (inp["N"], inp["N_wide"]) == (900, 3500)          # чужой ключ S.IV.registered победил максимумом (честно — 877 / 3459, test_honest_recount_is_clean)


def test_y5_without_exclusion_caught(monkeypatch, tmp_path):     # лучший период 2023 не исключён: У5-S = общий Δ < 0 вместо > 0
    f = lambda a, b: (lambda d, tp, h: np.where(tp.year.to_numpy() == 2023, a, b) * (2 * h - 1))
    (tmp_path / "y5").mkdir()
    w = W.build(tmp_path / "y5", monkeypatch, sh={"ta": f(1.5, -0.05), "tac": -0.1, "tax": -0.1, "tap": -0.1})
    W.activate(w, monkeypatch)
    row = lambda t: t["guard"].query("set == 'к S-RCK' and id == 'У5-S'").iloc[0]
    honest = E.compute(E.load_inputs(**W.kw(w)))
    W.mutate(monkeypatch, G_, [("    keep = ~SS.period_masks(pd.DatetimeIndex(tp))[best]", "    keep = np.ones(len(tp), bool)")], tmp_path)
    mut = E.compute(E.load_inputs(**W.kw(w)))
    assert row(honest)["value"] > 0 and not row(honest)["passed"] and "2023" in row(honest)["condition"]
    assert row(mut)["value"] < 0 and row(mut)["passed"]
