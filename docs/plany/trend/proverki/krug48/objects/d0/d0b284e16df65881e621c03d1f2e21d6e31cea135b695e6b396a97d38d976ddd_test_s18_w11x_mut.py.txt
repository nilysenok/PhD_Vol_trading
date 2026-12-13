"""W11 MT: мутации разд. 8 плана. Модульные — копии исходников `w11x*.py` в tmp_path с одной подменой (боевые файлы не правятся); табличные — копии DataFrame / текста.
Каждая мутация обязана ронять детектор (`chk_*` синтетики, `problems_*` реальных таблиц и отчёта, `build` с отказом, `X.compare`, `X.main --check`), а честный вариант — проходить."""
from __future__ import annotations

import importlib.util
import shutil

import numpy as np
import pandas as pd
import pytest

import test_s18_w11x_doc as DT
import test_s18_w11x_real as RL
import test_s18_w11x_syn as SY
from models_v2.s18 import w11x as X
from models_v2.s18 import w11x_chk as CHKM

CAUGHT = (AssertionError, SystemExit)
SRC = X.ROOT / "models_v2/s18"


def load_mut(tmp, name, *repl):
    src = (SRC / (name + ".py")).read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, "якорь мутации не найден ровно один раз: " + old
        src = src.replace(old, new)
    f = tmp / (name + "_mut.py")
    f.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name + "_mut", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def caught(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except CAUGHT:
        return True
    return False


DB_MUT = {
    "dbar_from_pct_difference": ("    dbar = float(dt.mean())\n", "    dbar = float(100 * (q[H] - q[U]) / q[U] - 100 * (q[S1] - q[S2]) / q[S2])\n", SY.chk_core),
    "p_two_is_one_sided": ('p2 = r["p_one"] if mode == "one" else two_sided(r["stat"])', 'p2 = r["p_one"]', SY.chk_core),
    "bootstrap_one_sided": ("p_boot2=min(1.0, 2 * min(np.sum(bm >= 0) + 1, np.sum(bm <= 0) + 1) / (len(bm) + 1))", "p_boot2=(np.sum(bm <= 0) + 1) / (len(bm) + 1)", SY.chk_core),
    "identity_b_dir_sign": ("bdir=q[H] - q[S1]", "bdir=q[S1] - q[H]", SY.chk_rows),
    "identity_e_a_sign": ("eA=q[H] - q[U]", "eA=q[U] - q[H]", SY.chk_rows),
    "day_is_23_feb": ('EARLY, DAY, ACTIVE_FROM, TOL = 649, "2022-02-24"', 'EARLY, DAY, ACTIVE_FROM, TOL = 649, "2022-02-23"', SY.chk_rows),
    "early_dt_zero_not_enforced": (' or r["nzero"] < EARLY or not np.all(dt[:EARLY] == 0.0)', "", SY.chk_rows),
    "tolerance_blown": ("EARLY, DAY, ACTIVE_FROM, TOL = 649,", "EARLY, DAY, ACTIVE_FROM, TOL = 649,"[:0] + "EARLY, DAY, ACTIVE_FROM, TOL = 649,", None),
    "p0_in_comparison": (", coef_summary(mh, mb), pd.DataFrame(fit)]", ', coef_summary(mh, mb, ["p0"] + COLS), pd.DataFrame(fit)]', SY.chk_coef),
    "corr_by_rows_not_months": ('return g.groupby("m", sort=True)[COLS + ["p0"]].first()', 'return g[COLS + ["p0"]]', SY.chk_coef),
    "sd_ddof0": ("sd_h=a.std(ddof=1)", "sd_h=a.std(ddof=0)", SY.chk_coef),
    "month_identity_not_checked": ('if first != "2020-08" or mh.loc[first, COLS].to_numpy(float).tobytes() != m1.loc[first, COLS].to_numpy(float).tobytes():', "if False:", SY.chk_coef),
    "p0_nonzero_not_refused": ('if not np.all(mh["p0"].to_numpy() == 0.0):', "if False:", SY.chk_coef),
}
DB_MUT.pop("tolerance_blown")


@pytest.mark.parametrize("name", list(DB_MUT))
def test_dbase_module_mutations_caught(tmp_path, name):
    old, new, det = DB_MUT[name]
    assert not caught(det, SY.DBM), "честный модуль обязан проходить детектор"
    assert caught(det, load_mut(tmp_path, "w11x_dbase", (old, new))), name


DOC_MUT = {
    "verdict_sign": ("w11x_doc", ("if not delta < 0:", "if not delta > 0:"), SY.chk_verdict),
    "confirmed_by_p_dm": ("w11x_doc", ("if p_holm < S.ALPHA and p_spa < S.ALPHA:", "if p_dm < S.ALPHA:"), SY.chk_verdict),
    "confirmed_holm_or_spa": ("w11x_doc", ("if p_holm < S.ALPHA and p_spa < S.ALPHA:", "if p_holm < S.ALPHA or p_spa < S.ALPHA:"), SY.chk_verdict),
    "confirmed_holm_boundary": ("w11x_doc", ("if p_holm < S.ALPHA and p_spa < S.ALPHA:", "if p_holm <= 0.06 and p_spa < S.ALPHA:"), SY.chk_verdict),
    "ident_disabled": ("w11x_doc", ("    if bad:\n", "    if False:\n"), SY.chk_ident),
    "ident_table_ignores_base_qlike": ("w11x_doc", (' and IO.same(r["qlike_b"], tb.at[r["base"], "qlike"])', ""), SY.chk_ident),
    "scan_case_sensitive": ("w11x_doc", ("for m in re.finditer(p, text, re.I)]", "for m in re.finditer(p, text)]"), SY.chk_scan),
    "scan_no_replacement_pattern": ("w11x_doc", ('r"(?<!не )замен\\w*", ', ""), SY.chk_scan),
}


@pytest.mark.parametrize("name", list(DOC_MUT))
def test_doc_module_mutations_caught(tmp_path, name):
    mod, (old, new), det = DOC_MUT[name]
    assert not caught(det, SY.DOCM)
    assert caught(det, load_mut(tmp_path, mod, (old, new))), name


def build_flag(mod, D) -> bool:
    try:
        T = mod.build(D)
    except CAUGHT:
        return True
    return bool(RL.problems_main(T["m"], D["st"], D["w8"]) or RL.problems_dbase(T["db"]))


BUILD_MUT = {
    "nominal_flag_inverted": [('nominal=bool(r["delta_pct"] < 0 and r["p_dm"] < S.ALPHA)', 'nominal=bool(r["delta_pct"] > 0 and r["p_dm"] < S.ALPHA)')],
    "dq_abs_reversed": [('dq_abs=r["qlike_h"] - r["qlike_b"]', 'dq_abs=r["qlike_b"] - r["qlike_h"]')],
    "reverse_row_4a": [('        r = AT._row("main", "M", hid, h, b, ls, tp, allm)\n', '        r = AT._row("main", "M", hid, b, h, ls, tp, allm)\n')],
    "bonferroni_not_applied": [('min(1.0, N * r["p_dm"]) if adj == "Бонферрони N" else p_adj', 'r["p_dm"] if adj == "Бонферрони N" else p_adj')],
    "n_equals_rows": [('ls, tp, N, st = D["ls"], D["tp"], D["N"], D["st"]', 'ls, tp, N, st = D["ls"], D["tp"], len(D["st"]), D["st"]')],
    "holm_not_applied_to_main_rows": [('float(S.holm_n([r0["p_dm"]], N)[0])', 'float(r0["p_dm"])')],
    "eff_s_reversed": [('EFF = ("H-Z:eff-S", "W8-S1c", "W8-S2n")', 'EFF = ("H-Z:eff-S", "W8-S2n", "W8-S1c")')],
    "dbase_n_equals_rows": [('DB.dbase_rows(D["ls"], D["tp"], D["d"], D["N"])', 'DB.dbase_rows(D["ls"], D["tp"], D["d"], len(D["st"]))')],
    "family_row_dropped_from_main": [('("H-Z2", H, "S-RCK"), ', "")],
}


@pytest.mark.parametrize("name", list(BUILD_MUT))
def test_build_mutations_refused_by_identity_with_estimator_or_flagged_in_table(tmp_path, name):
    D, _ = RL.world()
    assert not build_flag(X, D)
    assert build_flag(load_mut(tmp_path, "w11x", *BUILD_MUT[name]), D), name


def test_n_max_over_keys_refused_on_load(monkeypatch):
    D, _ = RL.world()
    real = X.C.registered
    cp = X.C.read_cp(D["ps"].ckpt)
    assert real(cp, "Z", "W11")["n"] == D["N"] == 1045, "N — из своего ключа"
    monkeypatch.setattr(X.C, "registered", lambda cp_, x, w="W1": dict(real(cp_, x, w), n=real(cp_, x, w)["n"] + 7))
    assert caught(X.load)


def test_dropped_day_and_eff_s_qlike_off_by_1e9_refused(tmp_path):
    D, _ = RL.world()
    k = np.flatnonzero(np.asarray(pd.DatetimeIndex(D["tp"]) != SY.DAY))
    D3 = dict(D, tp=pd.DatetimeIndex(D["tp"])[k], ls={n: np.asarray(v)[k] for n, v in D["ls"].items()})
    assert caught(X.build_rows, D3), "24.02.2022 выброшен из основной оценки (n = 2197)"
    # двойная защита: без проверки n = 2198 строки 2197 дат всё равно отказаны тождеством со строкой оценщика (мутант «снята проверка n» поведенчески эквивалентен)
    assert caught(load_mut(tmp_path, "w11x", ('if r["n"] != 2198:', "if False:")).build_rows, D3)
    assert caught(X.build, dict(D, w8=D["w8"].assign(qlike=D["w8"]["qlike"] * (1 + 1e-9))))


TABLE_MUT = {
    "delta_sign": lambda m: m.assign(delta_pct=-m["delta_pct"]),
    "p_one_minus_p": lambda m: m.assign(p_dm=np.where(m["hypothesis"] == "H-Z:U1n", 1 - m["p_dm"], m["p_dm"])),
    "p_boot_one_minus_p": lambda m: m.assign(p_boot=np.where(m["hypothesis"] == "H-Z:S1c", 1 - m["p_boot"], m["p_boot"])),
    "n_equals_rows": lambda m: m.assign(n_holm=len(m)),
    "n_max_over_keys": lambda m: m.assign(n_holm=1052),
    "p_adj_n_rows": lambda m: m.assign(n_holm=len(m), p_adj=np.where(m["block"] == "main", np.minimum(1, len(m) * m["p_dm"]), m["p_adj"])),
    "p_adj_not_min_one": lambda m: m.assign(p_adj=np.where(m["hypothesis"] == "H-Z:U1n", 1045 * m["p_dm"], m["p_adj"])),
    "confirmed_at_p_holm_ge_005": lambda m: m.assign(verdict=np.where(m["hypothesis"] == "H-Z:U1n", "подтверждено (p Холма N < 0,05 и p SPA < 0,05)", m["verdict"])),
    "confirmed_on_eff_s": lambda m: m.assign(verdict=np.where(m["hypothesis"] == "H-Z:eff-S", "подтверждено (p Холма N < 0,05 и p SPA < 0,05)", m["verdict"])),
    "reverse_row_4a": lambda m: m.assign(series=np.where(m["hypothesis"] == "H-Z:S1c", "W8-S1c", m["series"]), base=np.where(m["hypothesis"] == "H-Z:S1c", "W11-S1cA", m["base"])),
    "eff_s_reversed": lambda m: m.assign(series=np.where(m["hypothesis"] == "H-Z:eff-S", "W8-S2n", m["series"]), base=np.where(m["hypothesis"] == "H-Z:eff-S", "W8-S1c", m["base"])),
    "eff_s_qlike_off_1e9": lambda m: m.assign(qlike_h=np.where(m["hypothesis"] == "H-Z:eff-S", m["qlike_h"] * (1 + 1e-9), m["qlike_h"])),
    "substituted_number_in_csv": lambda m: m.assign(p_dm=np.where(m["hypothesis"] == "ref|W11-S1cA|W1-A", m["p_dm"] + 1e-6, m["p_dm"])),
    "day_2198_to_2197": lambda m: m.assign(n=np.where(m["hypothesis"] == "H-Z:U1n", 2197, m["n"])),
    "nominal_flag_wrong": lambda m: m.assign(nominal=~m["nominal"]),
    "family_p_holm_swapped_with_raw": lambda m: m.assign(p_adj=np.where(m["hypothesis"] == "H-ZK3", m["p_dm"], m["p_adj"])),
}


@pytest.mark.parametrize("name", list(TABLE_MUT))
def test_table_mutations_caught(name):
    mc, st, w8 = RL.csv_m(), RL.rd(RL.EST), RL.rd(RL.W8T).set_index("series")
    assert RL.problems_main(mc, st, w8) == []
    assert RL.problems_main(TABLE_MUT[name](mc), st, w8), name


YEAR_MUT = {
    "dropped_period_contribution": lambda y: y.assign(contrib_pct=np.where((y["hypothesis"] == "H-Z:U1n") & (y["period"] == "2022") & (y["split"] == "row"), 0.0, y["contrib_pct"])),
    "dropped_date_sum": lambda y: y.assign(contrib_pct=np.where((y["hypothesis"] == "H-Z:U1n") & (y["period"] == "2023") & (y["split"] == "row"), y["contrib_pct"] - 1e-4, y["contrib_pct"])),
    "dbase_dropped_date_sum": lambda y: y.assign(contrib_abs=np.where((y["split"] == "dbase") & (y["period"] == "2021"), y["contrib_abs"] + 1e-9, y["contrib_abs"])),
    "dbase_half_shifted": lambda y: y.assign(contrib_abs=np.where((y["split"] == "dbase") & (y["period"] == "h1_2018-2021"), y["contrib_abs"] + 1e-8, y["contrib_abs"])),
}


@pytest.mark.parametrize("name", list(YEAR_MUT))
def test_years_table_mutations_caught(name):
    m, y, db = RL.csv_m(), RL.csv_y(), RL.csv_db()
    assert RL.problems_years(y, m, db) == []
    assert RL.problems_years(YEAR_MUT[name](y), m, db), name


DBASE_MUT = {
    "p_two_is_one_sided": lambda d: d.assign(p_two=d["p_one_info"]),
    "dbar_from_pct": lambda d: d.assign(dbar=d["dbar"] + 1e-6),
    "bonferroni_n_rows": lambda d: d.assign(p_bonf_N=np.minimum(1, 30 * d["p_two"]), n_holm=30),
    "n_zero_below_649": lambda d: d.assign(n_zero=600),
    "identity_gap_nonzero": lambda d: d.assign(gap_periods=1e-8),
    "day_not_dropped": lambda d: d.assign(n_wo_day=2198),
}


@pytest.mark.parametrize("name", list(DBASE_MUT))
def test_dbase_table_mutations_caught(name):
    db = RL.csv_db()
    assert RL.problems_dbase(db) == []
    assert RL.problems_dbase(DBASE_MUT[name](db)), name


REPORT_MUT = {
    "number_substituted": ("-0.094 %", "-0.095 %"),
    "better_worse_flipped": ("| S-RCK | -1.780 % | лучше |", "| S-RCK | -1.780 % | не лучше |"),
    "delta_sign_in_report": ("| S-RCK | -1.780 % | лучше |", "| S-RCK | +1.780 % | лучше |"),
    "winner_named": ("победитель не называется", "победитель: W11-S1cA"),
    "srck_replaced": ("S-RCK и W1-A не заменяются", "заменить S-RCK рядом W11-S1cA"),
    "new_method_claimed": ("W11-S1cA — не новый метод", "W11-S1cA — НОВЫЙ МЕТОД"),
    "strict_factorial_claimed": ("не строгий факторный эксперимент", "строгий факторный эксперимент"),
    "sum_of_percents": ("Проценты не складываются.", "Сумма Δ % даёт итог."),
    "confirmed_phrase_without_cause": ("номинально (p DM < 0,05); не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)", "подтверждено (p Холма N < 0,05 и p SPA < 0,05)"),
    "independent_check_claimed": ("не проводилась (возможна только на датах после 2026-11-10)", "проведена"),
    "dbase_conclusion_flipped": ("Эффект способа обучения зависит от основы — только номинально", "Различие эффектов не обнаружено"),
    "dbar_substituted": ("| d̄ = mean d_t | +9.407e-05 |", "| d̄ = mean d_t | +9.409e-05 |"),
}


@pytest.mark.parametrize("name", list(REPORT_MUT))
def test_report_text_mutations_caught(name):
    txt, m, db = DT.OUTS["REPORT"].read_text(encoding="utf-8"), RL.csv_m(), RL.csv_db()
    assert DT.problems_report(txt, m, db) == []
    old, new = REPORT_MUT[name]
    assert old in txt and DT.problems_report(txt.replace(old, new, 1), m, db), name


@pytest.mark.parametrize("old,new", [(" pct(r.delta_pct), \"[%s; %s]\"", " pct(-r.delta_pct), \"[%s; %s]\""), ("\"лучше\" if r.delta_pct < 0 else \"не лучше\"", "\"лучше\" if r.delta_pct > 0 else \"не лучше\""),
                                     ('["d̄ = mean d_t", abs_(db.dbar)]', '["d̄ = mean d_t", abs_(-db.dbar)]'), ("f(r.p_adj), f(r.p_holm_wave), r.adj]", "f(r.p_dm), f(r.p_holm_wave), r.adj]")])
def test_doc_module_mutations_flip_report_numbers_and_words(tmp_path, old, new):
    D, T, rep, ctx = DT.ctx_rep()
    mc, db = RL.csv_m(), RL.csv_db()
    assert DT.problems_report(rep, mc, db) == []
    mut = load_mut(tmp_path, "w11x_doc", (old, new))
    assert DT.problems_report(mut.render(T, ctx), mc, db), old


@pytest.mark.parametrize("name,old,new", [("code", "код sha256 ", "код sha256 0"), ("input", "W11_STAT_PLAN.md=", "W11_STAT_PLAN.md=0"), ("time_before_key", "записано 2026-", "записано 2020-")])
def test_header_mutations_caught(tmp_path, name, old, new):
    for k in ("MAIN", "REPORT", "DBASE"):
        src = DT.OUTS[k]
        assert DT.problems_header(src) == []
        dst = tmp_path / src.name
        dst.write_text(src.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
        assert DT.problems_header(dst), (name, k)


def test_code_sha_stale_in_module_makes_check_fail(monkeypatch, tmp_path):
    D, tx = DT.texts()
    for p in DT.OUTS.values():
        shutil.copy(p, tmp_path / p.name)
    monkeypatch.setattr(X, "OUT", {k: tmp_path / p.name for k, p in DT.OUTS.items()})
    assert X.compare(D, tx) == []
    monkeypatch.setattr(X, "code_sha", lambda: "0" * 64)
    assert sorted(X.compare(D, tx)) == sorted(DT.OUTS), "устаревший sha кода в шапке ловится во всех пяти выходах"


@pytest.fixture
def check_world(tmp_path, monkeypatch):
    (tmp_path / "Z").mkdir()
    shutil.copy(X.REP / "Z/EVAL_STATS.csv", tmp_path / "Z/EVAL_STATS.csv")
    for p in DT.OUTS.values():
        shutil.copy(p, tmp_path / p.name)
    monkeypatch.setattr(X, "REP", tmp_path)
    monkeypatch.setattr(X, "OUT", {k: tmp_path / p.name for k, p in DT.OUTS.items()})
    monkeypatch.setattr(X, "compare", lambda *a: [])
    return tmp_path


def test_write_inside_check_is_detected_and_honest_check_passes(check_world, monkeypatch, capsys):
    monkeypatch.setattr(CHKM, "run", lambda D, T: [])
    assert X.main(["--check"]) == 0 and "check: ok" in capsys.readouterr().out
    monkeypatch.setattr(CHKM, "run", lambda D, T: [(check_world / "W11_MAIN.csv").write_text("x"), []][1])
    assert X.main(["--check"]) == 1 and "РАЗЛИЧАЮТСЯ" in capsys.readouterr().out


def test_write_in_check_mutation_ro_always_true_is_caught_by_the_same_test(check_world, monkeypatch, capsys, tmp_path):
    mod = load_mut(tmp_path, "w11x", ("ro = sha_files(D) == before", "ro = True"))
    for k, v in (("REP", X.REP), ("OUT", X.OUT)):
        setattr(mod, k, v)
    monkeypatch.setattr(mod, "compare", lambda *a: [])
    monkeypatch.setattr(CHKM, "run", lambda D, T: [(check_world / "W11_MAIN.csv").write_text("x"), []][1])
    assert mod.main(["--check"]) == 0 and "РАЗЛИЧАЮТСЯ" not in capsys.readouterr().out, "мутант не видит записи"
    shutil.copy(DT.OUTS["MAIN"], check_world / "W11_MAIN.csv")
    assert X.main(["--check"]) == 1, "а боевой модуль видит"
