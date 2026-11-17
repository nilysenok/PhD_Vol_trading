"""W10 MT: мутации разд. 8 плана. Модульные — копии исходников `w10x*.py` в tmp_path с одной подменой (боевые файлы не правятся); табличные — копии DataFrame / текста.
Каждая мутация обязана ронять детектор (`chk_*` синтетики, `problems_*` реальных таблиц, `X.build` с отказом, `X.compare`, `X.main --check`), а честный вариант — проходить."""
from __future__ import annotations

import copy
import importlib.util
import shutil

import numpy as np
import pandas as pd
import pytest

import test_s18_w10x_doc as DT
import test_s18_w10x_real as RL
import test_s18_w10x_syn as SY
from models_v2.s18 import w10x as X
from models_v2.s18 import w10x_chk as CHKM
from models_v2.s18 import w1_eval_cfg as C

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


DG_MUT = {
    "conc_by_abs_g": ('o = np.argsort(-g, kind="stable")', 'o = np.argsort(-np.abs(g), kind="stable")', SY.chk_conc),
    "conc_gross_denominator": ("share = (lambda s: s / G) if G > 0", "share = (lambda s: s / float(np.maximum(g, 0).sum())) if G > 0", SY.chk_conc),
    "conc_sign_g": ("g = np.asarray(lb, float) - np.asarray(lh, float)", "g = np.asarray(lh, float) - np.asarray(lb, float)", SY.chk_conc),
    "day_sign_delta": ("d, n, qb = ls[h] - ls[b], len(tp), float(ls[b].mean())", "d, n, qb = ls[b] - ls[h], len(tp), float(ls[b].mean())", SY.chk_day),
    "day_other_date": ('DAY = pd.Timestamp("2022-02-24")', 'DAY = pd.Timestamp("2022-02-23")', SY.chk_day),
    "thresholds_whole_sample": ('(tpv <= dv[i]) if mode == "pit"', 'np.ones(len(rv), bool) if mode == "pit"', SY.chk_pit),
    "thresholds_with_self_date": ('(tpv <= dv[i]) if mode == "pit"', '(tpv <= tpv[i]) if mode == "pit"', SY.chk_pit),
    "price_na_group_dropped": ('GROUPS = ("hi", "mid", "lo", "na")', 'GROUPS = ("hi", "mid", "lo")', SY.chk_price),
}


@pytest.mark.parametrize("name", list(DG_MUT))
def test_diag_module_mutations_caught(tmp_path, name):
    old, new, det = DG_MUT[name]
    assert not caught(det, SY.DG), "честный модуль обязан проходить детектор"
    assert caught(det, load_mut(tmp_path, "w10x_diag", (old, new))), name


X_MUT = {
    "verdict_sign": ("if not delta < 0:", "if not delta > 0:"),
    "confirmed_by_p_dm": ("if p_holm < S.ALPHA and p_spa < S.ALPHA:", "if p_dm < S.ALPHA:"),
    "confirmed_holm_or_spa": ("if p_holm < S.ALPHA and p_spa < S.ALPHA:", "if p_holm < S.ALPHA or p_spa < S.ALPHA:"),
    "confirmed_ignores_holm_005_boundary": ("if p_holm < S.ALPHA and p_spa < S.ALPHA:", "if p_holm <= 0.06 and p_spa < S.ALPHA:"),
}


@pytest.mark.parametrize("name", list(X_MUT))
def test_verdict_mutations_caught(tmp_path, name):
    assert not caught(SY.chk_verdict, X)
    assert caught(SY.chk_verdict, load_mut(tmp_path, "w10x", X_MUT[name]))


def test_ident_disabled_mutation_caught(tmp_path):
    assert not caught(SY.chk_ident, X)
    assert caught(SY.chk_ident, load_mut(tmp_path, "w10x", ("    if bad:\n", "    if False:\n")))


BUILD_MUT = {
    "p_as_one_minus_reverse": [("        r = AT._row(\"main\", \"M\", hid, h, b, ls, tp, allm)\n",
                                "        r = AT._row(\"main\", \"M\", hid, h, b, ls, tp, allm)\n        r[\"p_boot\"] = 1.0 - AT._row(\"main\", \"M\", hid, b, h, ls, tp, allm)[\"p_boot\"]\n")],
    "reverse_row_4a": [("r0 = AT._row(\"main\", \"M\", hid, Y1, b, ls, tp, allm)", "r0 = AT._row(\"main\", \"M\", hid, b, Y1, ls, tp, allm)"), ("add(\"main\", hid, Y1, b, ", "add(\"main\", hid, b, Y1, ")],
    "n_equals_rows": [("ls, tp, N, st = D[\"ls\"], D[\"tp\"], D[\"N\"], D[\"st\"]", "ls, tp, N, st = D[\"ls\"], D[\"tp\"], len(D[\"st\"]), D[\"st\"]")],
    "holm_not_applied_to_main_rows": [("float(S.holm_n([r0[\"p_dm\"]], N)[0])", "float(r0[\"p_dm\"])")],
}


@pytest.mark.parametrize("name", list(BUILD_MUT))
def test_build_mutations_refused_by_identity_with_estimator_or_flagged_in_table(tmp_path, name):
    D, m, y = RL.world()
    assert not RL.problems_main(m, D["st"])
    try:
        mm, _ = load_mut(tmp_path, "w10x", *BUILD_MUT[name]).build(D)
    except CAUGHT:
        return
    assert RL.problems_main(mm, D["st"]), name


def test_n_max_over_keys_and_dropped_day_refused():
    D, m, y = RL.world()
    cp = copy.deepcopy(C.read_cp(D["ps"].ckpt))
    cp["S.W99.Z.registered"] = dict(n=D["N"] + 7)
    assert C.registered(cp, "Y", "W10")["n"] == D["N"], "N берётся из своего ключа, а не по максимуму"
    mx = max(v["n"] for k, v in cp.items() if k.endswith(".registered") and isinstance(v, dict) and "n" in v)
    assert mx != D["N"]
    mn, _ = X.build(dict(D, N=mx))   # все p Холма = 1 и при N 1043, и при 1050: значения не различают, различает колонка n_holm
    assert RL.problems_main(mn, D["st"]) and not RL.problems_main(m, D["st"])
    k = np.flatnonzero(np.asarray(pd.DatetimeIndex(D["tp"]) != SY.DAY))
    D3 = dict(D, tp=pd.DatetimeIndex(D["tp"])[k], rv=np.asarray(D["rv"])[k], d=pd.DatetimeIndex(D["d"])[k], F={n: np.asarray(v)[k] for n, v in D["F"].items()},
              ls={n: np.asarray(v)[k] for n, v in D["ls"].items()})
    assert caught(X.build, D3), "24.02.2022 выброшен из основной оценки (n = 2197)"


def test_load_with_max_over_keys_registered_refused(monkeypatch):
    real = C.registered
    monkeypatch.setattr(C, "registered", lambda cp, x, w="W1": dict(real(cp, x, w), n=real(cp, x, w)["n"] + 7))
    assert caught(X.load)


def test_q_l_reversed_and_technical_row_built_by_mutated_modules(tmp_path, monkeypatch):
    D, m, y = RL.world()
    mm, _ = load_mut(tmp_path, "w10x", ('EXTRA = ("H-Y:Q-L", "W9-U1n", "W10-Y1l")', 'EXTRA = ("H-Y:Q-L", "W10-Y1l", "W9-U1n")')).build(D)
    assert RL.problems_main(mm, D["st"]) and not RL.problems_main(m, D["st"])
    t = load_mut(tmp_path, "w10x", ('("H-Y1c1", Y1, "W10-Y1e"))', '("H-Y1c1", Y1, "W10-Y1e"), ("H-Y:W10-Y1e|W10-Y1", "W10-Y1e", Y1))'))
    try:
        mt, _ = t.build(D)
    except SystemExit:
        return
    assert RL.problems_main(mt, D["st"])


TABLE_MUT = {
    "delta_sign": lambda m: m.assign(delta_pct=-m["delta_pct"]),
    "p_one_minus_p": lambda m: m.assign(p_dm=np.where(m["hypothesis"] == "H-Y1", 1 - m["p_dm"], m["p_dm"])),
    "n_equals_rows": lambda m: m.assign(n_holm=len(m)),
    "n_max_over_keys": lambda m: m.assign(n_holm=1050),
    "p_adj_n_rows": lambda m: m.assign(n_holm=len(m), p_adj=np.where(m["block"] == "main", np.minimum(1, len(m) * m["p_dm"]), m["p_adj"])),
    "p_adj_not_min_one": lambda m: m.assign(p_adj=np.where(m["hypothesis"] == "H-Y:U1n", 1043 * m["p_dm"], m["p_adj"])),
    "confirmed_at_p_holm_ge_005": lambda m: m.assign(verdict=np.where(m["hypothesis"] == "H-Y2", "подтверждено (p Холма N < 0,05 и p SPA < 0,05)", m["verdict"])),
    "confirmed_on_delta_positive": lambda m: m.assign(verdict=np.where(m["hypothesis"] == "H-Y:U1n", "подтверждено (p Холма N < 0,05 и p SPA < 0,05)", m["verdict"])),
    "q_l_reversed": lambda m: m.assign(series=np.where(m["hypothesis"] == "H-Y:Q-L", "W10-Y1l", m["series"]), base=np.where(m["hypothesis"] == "H-Y:Q-L", "W9-U1n", m["base"])),
    "reverse_row_4a": lambda m: m.assign(series=np.where(m["hypothesis"] == "H-Y:S2n", "W8-S2n", m["series"]), base=np.where(m["hypothesis"] == "H-Y:S2n", "W10-Y1", m["base"])),
    "technical_row_shown": lambda m: pd.concat([m, m.iloc[[3]].assign(hypothesis="H-Y:W10-Y1e|W10-Y1", base="W10-Y1e", series="W10-Y1")], ignore_index=True),
    "substituted_number_in_csv": lambda m: m.assign(p_dm=np.where(m["hypothesis"] == "ref|W10-Y1|W1-A", m["p_dm"] + 1e-6, m["p_dm"])),
    "day_2198_to_2197": lambda m: m.assign(n=np.where(m["hypothesis"] == "H-Y1", 2197, m["n"])),
    "nominal_flag_wrong": lambda m: m.assign(nominal=~m["nominal"]),
}


@pytest.mark.parametrize("name", list(TABLE_MUT))
def test_table_mutations_caught(name):
    D, m, y = RL.world()
    mc = RL.csv_m()
    assert RL.problems_main(mc, D["st"]) == []
    assert RL.problems_main(TABLE_MUT[name](mc), D["st"]), name


YEAR_MUT = {
    "dropped_period_contribution": lambda y: y.assign(contrib_pct=np.where((y["hypothesis"] == "H-Y1") & (y["period"] == "2022"), 0.0, y["contrib_pct"])),
    "dropped_date_sum": lambda y: y.assign(contrib_pct=np.where((y["hypothesis"] == "H-Y1") & (y["period"] == "hi"), y["contrib_pct"] - 1e-4, y["contrib_pct"])),
    "na_group_dropped": lambda y: y[~((y["split"] == "rv_pit") & (y["period"] == "na"))],
    "half_wrong_delta_total": lambda y: y.assign(delta_total_pct=np.where(y["kind"] == "half", y["delta_total_pct"] + 1e-6, y["delta_total_pct"])),
}


@pytest.mark.parametrize("name", list(YEAR_MUT))
def test_years_table_mutations_caught(name):
    m, y = RL.csv_m(), RL.csv_y()
    assert RL.problems_years(y, m) == []
    assert RL.problems_years(YEAR_MUT[name](y), m), name


REPORT_MUT = {
    "number_substituted": ("+0.434 %", "+0.435 %"),
    "better_worse_flipped": ("| W10-Y1l | -0.594 % | лучше |", "| W10-Y1l | -0.594 % | не лучше |"),
    "delta_sign_in_report": ("| S-RCK | -1.261 % | лучше |", "| S-RCK | +1.261 % | лучше |"),
    "winner_named": ("победитель не называется", "победитель: W10-Y1"),
    "srck_replaced": ("S-RCK и W1-A не заменяются", "заменить S-RCK рядом W10-Y1"),
    "confirmed_phrase_without_cause": ("не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)", "подтверждено (p Холма N < 0,05 и p SPA < 0,05)"),
    "independent_check_claimed": ("не проводилась (возможна только на датах после 2026-11-10)", "проведена"),
}


@pytest.mark.parametrize("name", list(REPORT_MUT))
def test_report_text_mutations_caught(name):
    txt, m = DT.OUTS["REPORT"].read_text(encoding="utf-8"), RL.csv_m()
    assert DT.problems_report(txt, m) == []
    old, new = REPORT_MUT[name]
    assert old in txt and DT.problems_report(txt.replace(old, new, 1), m), name


def test_doc_module_mutations_flip_report_numbers_and_words(tmp_path):
    D, m, y, rep, ctx = DT.ctx_rep()
    mc, yc = RL.csv_m(), RL.csv_y()
    for old, new in ((" pct(r.delta_pct), \"[%s; %s]\"", " pct(-r.delta_pct), \"[%s; %s]\""), ("\"лучше\" if r.delta_pct < 0 else \"не лучше\"", "\"лучше\" if r.delta_pct > 0 else \"не лучше\"")):
        mut = load_mut(tmp_path, "w10x_doc", (old, new))
        assert DT.problems_report(mut.render(mc, yc, ctx), mc), old


@pytest.mark.parametrize("name,old,new", [("code", "код sha256 ", "код sha256 0"), ("input", "W10_STAT_PLAN.md=", "W10_STAT_PLAN.md=0"), ("time_before_key", "записано 2026-", "записано 2020-")])
def test_header_mutations_caught(tmp_path, name, old, new):
    for k in ("MAIN", "REPORT"):
        src = DT.OUTS[k]
        assert DT.problems_header(src) == []
        dst = tmp_path / src.name
        dst.write_text(src.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
        assert DT.problems_header(dst), (name, k)


@pytest.fixture
def check_world(tmp_path, monkeypatch):
    (tmp_path / "Y").mkdir()
    shutil.copy(X.REP / "Y/EVAL_STATS.csv", tmp_path / "Y/EVAL_STATS.csv")
    monkeypatch.setattr(X, "REP", tmp_path)
    monkeypatch.setattr(X, "compare", lambda *a: [])
    return tmp_path


def test_write_inside_check_is_detected_and_honest_check_passes(check_world, monkeypatch, capsys):
    monkeypatch.setattr(CHKM, "run", lambda D, m, y: [])
    assert X.main(["--check"]) == 0 and "check: ok" in capsys.readouterr().out
    monkeypatch.setattr(CHKM, "run", lambda D, m, y: [(check_world / "stray.csv").write_text("x"), []][1])
    assert X.main(["--check"]) == 1 and "РАЗЛИЧАЮТСЯ" in capsys.readouterr().out
