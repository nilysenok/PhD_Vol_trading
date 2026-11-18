"""W12-CL, мутанты: копии `wcl_model.py` / `wcl_walk.py` с подложенной ошибкой (вне дерева: `WCL_MUT_DIR`, по умолчанию tmp); каждый обязан быть пойман инвариантом из `test_s18_wcl_h.py`,
а честный модуль тем же инвариантом — проходит (тесты соседних файлов). Дорогие (RG-проход) — под `WCL_SLOW=1`. Журнал — `WCL_MUT_LOG`. Эквивалентный мутант (не включён): sd_q с ddof 0 / иной μ_q, sd_q — МНК инвариантен к масштабу и сдвигу q при наличии ln RV и константы, прогноз тот же до 1e-15."""
import importlib.util
import os
from pathlib import Path

import pytest

_s = importlib.util.spec_from_file_location("wcl_h", Path(__file__).with_name("test_s18_wcl_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
SLOW = bool(os.environ.get("WCL_SLOW"))

REQ = 'REG.require(TEAM, VARS[var], **({"trials": trials} if trials else {}))'
EXISTS = '    if f.exists():\n        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)'
RFC = "M.rg_forecast(th, lh[pos], lx[pos])"

D = dict(
    ols=lambda W, M, t: H.inv_ols(M), hm=lambda W, M, t: H.inv_harq_month(W), form=lambda W, M, t: H.inv_rg_formula(M),
    filt=lambda W, M, t: H.inv_filt_nll(M), rec=lambda W, M, t: H.inv_rg_recovery(M), fmin=lambda W, M, t: H.inv_fit_min(M),
    pit_h=lambda W, M, t: H.inv_pit(W, "harq"), pit_r=lambda W, M, t: H.inv_pit(W, "rg"), lead=lambda W, M, t: H.inv_lead_guard(W, "harq"),
    fb_h=lambda W, M, t: H.inv_fallback(W, "harq"), fb_r=lambda W, M, t: H.inv_fallback(W, "rg"), inp=lambda W, M, t: H.inv_inputs(W), bars=lambda W, M, t: H.inv_bars(W),
    refuse=lambda W, M, t: H.inv_refuse(W, t), rsyn=lambda W, M, t: H.inv_run_synthetic_refused(W, t), rmis=lambda W, M, t: H.inv_run_rv_mismatch(W, t),
    check=lambda W, M, t: H.inv_check(W, t), rgm=lambda W, M, t: H.inv_rg_month(W),
)
# (id, модуль, правки, детектор, что подложено, дорогой)
MUTS = [
    ("m01_ddof_n", "model", [("    return b, float(e @ e / (len(y) - X.shape[1]))", "    return b, float(e @ e / len(y))")], "ols", "σ̂² = rss/n вместо rss/(n−6)", 0),
    ("m02_no_s2_half", "model", [("    return np.exp(X @ b + 0.5 * s2)", "    return np.exp(X @ b)")], "ols", "F = exp(f) без σ̂²/2", 0),
    ("m03_formula_no_tau2", "model", [("0.5 * su2 - t2)", "0.5 * su2)")], "form", "формула E[RV] без −τ2", 0),
    ("m04_formula_no_su2", "model", [("+ 0.5 * su2 - t2)", "- t2)")], "form", "формула E[RV] без σ_u²/2", 0),
    ("m05_formula_tau1", "model", [("np.exp(t1 ** 2 / (2 * (1 - 2 * t2)))", "np.exp(t1 ** 2 / 2)")], "form", "член τ1 без деления на (1−2τ2)", 0),
    ("m06_filter_lookahead", "model", [("th[0] + th[1] * lh[t - 1] + th[2] * lx[t - 1]", "th[0] + th[1] * lh[t - 1] + th[2] * lx[t]")], "filt", "ln h_t по ln x_t (заглядывание)", 0),
    ("m07_reset_ignored", "model", [("(t == 0 or reset[t])", "(t == 0)")], "filt", "сброс цепочки на сегменте не работает", 0),
    ("m08_nll_no_lnsu", "model", [("s += lh[t] + r[t] * r[t] / h + th[7] + u * u / su2", "s += lh[t] + r[t] * r[t] / h + u * u / su2")], "filt", "NLL без ln σ_u²", 0),
    ("m09_h0_mean_lx", "model", [("h0 = float(np.log(np.mean(np.exp(lx))))", "h0 = float(np.mean(lx))")], "rec", "h0 = mean ln x вместо ln mean RV", 0),
    ("m10_bound_tau2", "model", [("(-0.45, 0.4)", "(-0.45, 0.6)")], "filt", "верхняя граница τ2 0,6 вместо 0,4", 0),
    ("m11_pick_max", "model", [('if best is None or res.fun < best["nll"] - 1e-12:', 'if best is None or res.fun > best["nll"] + 1e-12:')], "fmin", "из двух стартов выбран худший", 0),
    ("m12_harq_x_no_q", "model", [("lnrv, q * lnrv, lnw", "lnrv, q, lnw")], "ols", "регрессор q·ln RV заменён на q", 0),
    ("m13_forecast_no_gamma", "model", [("return rg_f_formula(th, th[0] + th[1] * lh + th[2] * lx)", "return rg_f_formula(th, th[0] + th[1] * lh)")], "form", "прогноз ln h_{t+1} без γ·ln x_t", 0),
    ("w01_closed_plus1_guarded", "walk", [("+ lead, len(dates))", "+ 1, len(dates))")], "hm", "пул D+1 (сторож отказывает)", 0),
    ("w02_closed_plus1_unguarded", "walk", [("+ lead, len(dates))", "+ 1, len(dates))"), ("if dates[last - 1] > d[a]:", "if False:")], "pit_h", "«закрыто + 1» без сторожа", 0),
    ("w03_guard_removed", "walk", [("if dates[last - 1] > d[a]:", "if False:")], "lead", "сторож пула снят", 0),
    ("w04_pool_whole_sample", "walk", [("i = np.arange(last - 1)", 'i = np.arange(len(day["date"]) - 1)')], "pit_h", "пул HARQ — вся выборка", 0),
    ("w05_seg_dropped", "walk", [('(day["seg"][i] == day["seg"][i + 1]) & ', "")], "hm", "пары через остановку 2022 в пуле", 0),
    ("w07_good_no_positive", "walk", [("good = np.isfinite(f) & (f > 0)", "good = np.isfinite(f)")], "fb_r", "F ≤ 0 принят как прогноз", 1),
    ("w08_good_no_finite", "walk", [("good = np.isfinite(f) & (f > 0)", "good = f > 0")], "fb_r", "F = inf принят как прогноз", 1),
    ("w09_active_always", "walk", [("np.where(good, f, Fb[a:b]), good,", "np.where(good, f, Fb[a:b]), True,")], "fb_h", "active = True на fallback", 0),
    ("w10_fallback_value", "walk", [("np.where(good, f, Fb[a:b])", "np.where(good, f, f)")], "fb_h", "fallback не подставляет S-RCK", 0),
    ("w11_clip", "walk", [("np.where(good, f, Fb[a:b])", "np.where(good, np.minimum(f, 10 * Fb[a:b]), Fb[a:b])")], "fb_h", "экстремальный прогноз обрезан на 10×S-RCK", 0),
    ("w12_nmin_harq_le", "walk", [("if len(i) < n_min:", "if len(i) <= n_min:")], "fb_h", "граница N_MIN HARQ нестрогая", 0),
    ("w13_nmin_rg_le", "walk", [("if last < n_min:", "if last <= n_min:")], "fb_r", "граница N_MIN RG нестрогая", 1),
    ("w14_nmin_ignored", "walk", [("if len(i) < n_min:", "if len(i) < 1:")], "fb_h", "N_MIN не применяется", 0),
    ("w15_inputs_wrong_day", "walk", [('np.array_equal(day["rv"][pt]', 'np.array_equal(day["rv"][pd_]')], "inp", "сверка RV на d вместо t⁺", 0),
    ("w16_require_after_data", "walk", [(REQ, "pass"), ("inp = inputs(day, fr)", REQ + "\n    inp = inputs(day, fr)")], "refuse", "реестр проверен после чтения данных", 0),
    ("w17_exists_removed", "walk", [(EXISTS, "    if False:\n        pass")], "refuse", "повторная запись не отказана", 0),
    ("w18_check_writes", "walk", [("    before, bad = lst(), []\n", '    before, bad = lst(), []\n    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "x.tmp").write_text("1")\n')], "check", "`--check` пишет файл", 0),
    ("w19_run_ref_cmp_off", "walk", [('not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy())', 'False and not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy())')], "rsyn", "сверка d, t_plus, rv с rck снята", 0),
    ("w20_run_rv_check_off", "walk", [('if not inp["rv_equal_rck"]:', "if False:")], "rmis", "сверка RV склада на t⁺ в run снята", 0),
    ("w21_rq_k_over_4", "walk", [("(g.size() / 3.0)", "(g.size() / 4.0)")], "bars", "RQ с K/4 вместо K/3", 0),
    ("w22_pool_side_left", "walk", [('side="right"', 'side="left"')], "hm", "пул без сессии D", 0),
    ("w23_rg_forecast_lookahead", "walk", [(RFC, "M.rg_forecast(th, lh[pos], lx[np.minimum(pos + 1, len(lx) - 1)])")], "rgm", "RG: ln x следующей сессии в прогнозе", 1),
    ("w26_rg_pool_whole_sample", "walk", [("M.fit_rg(r[:last], lx[:last], reset[:last])", "M.fit_rg(r, lx, reset)")], "pit_r", "пул RG — вся выборка", 1),
    ("w24_harq_features_d_plus_1", "walk", [("return M.harq_pred(X(pos), b, s2)", "return M.harq_pred(X(pos + 1), b, s2)")], "hm", "HARQ: признаки дня d+1", 0),
    ("w25_target_not_shifted", "walk", [("A[i + 1, 0]", "A[i, 0]")], "hm", "цель регрессии — ln RV той же сессии", 0),
]


@pytest.mark.parametrize("m", MUTS, ids=[m[0] for m in MUTS])
def test_mutant_is_caught(m, tmp_path):
    tag, which, edits, det, what, slow = m
    if slow and not SLOW:
        pytest.skip("WCL_SLOW=1: RG-проход")
    mm = H.load_mut(tag, "model", edits, tmp_path) if which == "model" else H.RM
    wm = H.load_mut(tag, "walk", edits if which == "walk" else [], tmp_path, model=mm if which == "model" else None)
    try:
        D[det](wm, mm, tmp_path / tag)
    except BaseException as e:                     # SystemExit / RuntimeError / AssertionError — любое падение инварианта = поймано
        H.log("%s | %s | детектор %s | поймана: True (%s)" % (tag, what, det, type(e).__name__))
        return
    H.log("%s | %s | детектор %s | поймана: НЕТ" % (tag, what, det))
    raise AssertionError("мутант %s (%s) не пойман детектором %s" % (tag, what, det))
