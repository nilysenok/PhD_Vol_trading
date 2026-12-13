"""S-AM-EVAL, тестировщик: числовые мутации оценки (AM-M7 и темы листа): Холм N = числу строк / максимум по `S.*.registered` (№ 103, № 178); знак Δ (№ 125); база Δ не S-RCK; обрезка дат; QLIKE как среднее годовых (№ 160);
Σ вкладов лет ≠ Δ; DX-LVL по всей выборке; У5-S без исключения лучшего периода. Мутант (копия исходника с заменой, monkeypatch) считает на подставном мире → свой независимый счёт `own_problems` (tests/am_eval_world.py) обязан дать
замечание нужного рода; на честном коде замечаний нет. Ключ, `--check`, подмена числа в CSV, AM-DEC-0 — tests/test_s18_am_eval_key.py; AM-DEC и «подтверждено» — test_s18_am_eval_dec.py."""
import hashlib

import numpy as np
import pytest

import am_eval_world as W
from models_v2.s18 import am_eval as E
from models_v2.s18 import am_eval_cfg as C


@pytest.fixture(scope="module", autouse=True)
def real_untouched():
    f = lambda: (hashlib.sha256(C.CKPT.read_bytes()).hexdigest() if C.CKPT.exists() else None, sorted(p.name for p in C.REP.glob("S_AM_*")))
    before = f()
    yield
    assert f() == before


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    w = W.build(tmp_path_factory.mktemp("am_mut"), mp)
    mp.undo()
    return w


def _recount(w, mp, tmp_path, mod, pairs):
    W.activate(w, mp)
    W.mutate(mp, mod, pairs, tmp_path)
    inp = E.load_inputs(**W.kw(w))
    return inp, W.own_problems(E.compute(inp), inp)


def test_honest_recount_is_clean(world, monkeypatch):
    W.activate(world, monkeypatch)
    inp = E.load_inputs(**W.kw(world))
    assert (inp["N"], inp["N_wide"]) == (877, 3459)                  # свой ключ S.AM.registered, не максимум (у S.IV.registered n = 900)
    assert W.own_problems(E.compute(inp), inp) == []


def test_mutation_harness_is_neutral(world, monkeypatch, tmp_path):     # контроль: «мутант» с заменой на себя даёт 0 замечаний — ловит именно подмена, а не обвязка
    inp, bad = _recount(world, monkeypatch, tmp_path, "am_eval_tab", [("S.holm_n(p, N), S.holm_n(p, N_wide)", "S.holm_n(p, N), S.holm_n(p, N_wide)")])
    assert bad == []


T_ = "am_eval_tab"
MUT = [("holm_n_equals_rows", T_, [("S.holm_n(p, N), S.holm_n(p, N_wide)", "S.holm_n(p, len(p)), S.holm_n(p, len(p))")], "Холм"),
       ("table_delta_sign", T_, [("100.0 * (q[k] - q[b]) / q[b]", "100.0 * (q[b] - q[k]) / q[b]")], "знак/база"),
       ("table_delta_not_from_base_level", T_, [("100.0 * (q[k] - q[b]) / q[b]", "100.0 * (q[k] - q[b]) / q[k]")], "знак/база"),
       ("dec_delta_not_from_base_level", "am_eval_gd", [("return 100.0 * (q[AM] - q[b]) / q[b]", "return 100.0 * (q[AM] - q[b]) / q[AM]")], "в DEC"),
       ("dec_delta_sign", "am_eval_gd", [("return 100.0 * (q[AM] - q[b]) / q[b]", "return 100.0 * (q[b] - q[AM]) / q[b]")], "в DEC"),
       ("dates_cut_in_qlike", T_, [("q = {k: float(ls[k].mean()) for k in F}", "q = {k: float(ls[k][50:].mean()) for k in F}")], "qlike"),
       ("dates_cut_in_main_stats", T_, [("y, allm, rows, idx = tp.year.to_numpy(), np.ones(len(tp), bool), [], S.idx_for(len(tp))", "y, allm, rows, idx = tp.year.to_numpy(), np.arange(len(tp)) >= 50, [], S.idx_for(len(tp))")], "n ≠ 2198"),
       ("qlike_mean_of_annual_means", T_, [("q = {k: float(ls[k].mean()) for k in F}", "q = {k: float(pd.Series(ls[k]).groupby(tp.year.to_numpy()).mean().mean()) for k in F}")], "qlike"),
       ("years_sum_not_delta", "a_eval_yr", [("mk, rows = T5.masks(tp), []", "mk, rows = {p: m for p, m in T5.masks(tp).items() if p != '2019'}, []")], "Σ вкладов"),
       ("lvl_whole_sample_not_month", "am_eval_cfg", [('m = r.groupby(pd.DatetimeIndex(d).to_period("M").astype(str).to_numpy()).transform("mean").to_numpy()', 'm = np.full(len(r), float(r.mean()))')], "DX-LVL"),
       ("n_max_over_registered_keys", "am_eval_cfg", [('    own = json.loads(Path(ckpt).read_text(encoding="utf-8")).get(REG)', '    _c = json.loads(Path(ckpt).read_text(encoding="utf-8"))\n    own = max((v for k_, v in _c.items() if k_.endswith(".registered")), key=lambda v: v["n"])')], "Холм")]


@pytest.mark.parametrize("nm,mod,pairs,key", MUT, ids=[m[0] for m in MUT])
def test_number_mutation_caught(world, monkeypatch, tmp_path, nm, mod, pairs, key):
    inp, bad = _recount(world, monkeypatch, tmp_path, mod, pairs)
    assert any(key in b for b in bad), (nm, bad[:3])
    if nm == "n_max_over_registered_keys":
        assert (inp["N"], inp["N_wide"]) == (900, 3500)          # чужой ключ S.IV.registered победил максимумом (честно — 877 / 3459, test_honest_recount_is_clean)


def test_y5_without_exclusion_caught(monkeypatch, tmp_path):     # лучший период 2023 не исключён: У5-S = общий Δ < 0 вместо > 0
    lam = lambda d, tp, rv, F0, a: np.where(tp.year.to_numpy() == 2023, 0.1, -0.01)
    (tmp_path / "y5").mkdir()
    w = W.build(tmp_path / "y5", monkeypatch, eps={"am": lam, "amt": -0.02, "amx": -0.02, "amp": -0.02})
    row = lambda t: t["guard"].query("set == 'к S-RCK' and id == 'У5-S'").iloc[0]
    honest = E.compute(E.load_inputs(**W.kw(w)))
    W.mutate(monkeypatch, "am_eval_gd", [("    keep = ~SS.period_masks(pd.DatetimeIndex(tp))[best]", "    keep = np.ones(len(tp), bool)")], tmp_path)
    mut = E.compute(E.load_inputs(**W.kw(w)))
    assert row(honest)["value"] > 0 and not row(honest)["passed"]
    assert row(mut)["value"] < 0 and row(mut)["passed"]
