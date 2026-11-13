"""S-AM-EVAL, тестировщик: AM-DEC по порядку разд. 6.6 и формулировки (6.5) на семи подставных мирах с известным ответом; мутации AM-M13-подобные для оценки: AM-DEC-1 без набора А/Б, без LVL, без H-AM4, без H-AM2/H-AM3,
порядок H-AM1, ответ «да» не при AM-DEC-1; «подтверждено» при p ≥ 0,05 (Холм N = 877 или SPA); У5-S без исключения лучшего периода; знак/слова (№ 125).
Ожидаемый код — свой счёт (tests/am_eval_world.py: own_code), не код автора (№ 172). Мутанты — копии исходников в tmp (или AM_MUT_DIR), подключаются monkeypatch."""
import numpy as np
import pandas as pd
import pytest

import am_eval_world as W
from models_v2.s18 import am_eval as E
from models_v2.s18 import am_eval_gd as GD
from models_v2.s18 import am_eval_par as PAR
from models_v2.s18 import am_eval_tab as T

BAD = dict(amt=-0.02, amx=-0.02, amp=-0.02)


def _lev(d, tp, rv, F0, act):     # помесячный сдвиг уровня к цели: AM ≈ DX-LVL (плюс слабая вредная условная часть)
    g = pd.Series(np.log(rv / F0)).groupby(d.to_period("M").astype(str).to_numpy()).transform("mean").to_numpy()
    return 0.03 * np.sign(g) * act


SC = {"d1": ({}, "1"), "d5": (dict(eps={**W.EPS, "am": -0.02}), "5"), "d3x": (dict(eps={**W.EPS, "amx": 0.03}), "3"), "d4": (dict(eps={**W.EPS, "amp": 0.03}), "4"), "d2": (dict(lay={**W.EPS, "am": -0.02}), "2"),
      "d3l": (dict(eps={"am": -0.003, **BAD}, level={"am": _lev}), "3"), "y5": (dict(eps={"am": lambda d, tp, rv, F0, a: np.where(tp.year.to_numpy() == 2023, 0.1, -0.01), **BAD}), "2")}
_cache = {}


@pytest.fixture
def scen(tmp_path_factory):
    def get(name):
        if name not in _cache:
            mp = pytest.MonkeyPatch()
            w = W.build(tmp_path_factory.mktemp("am_dec_" + name), mp, **SC[name][0])
            w["inp"] = E.load_inputs(**W.kw(w))
            w["t"] = E.compute(w["inp"])
            mp.undo()
            _cache[name] = w
        return _cache[name]
    return get


def _dec(w):
    t = w["t"]
    return GD.dec_rows(t["table"], t["guard"], t["stats"], PAR.diag(w["inp"]["frames"])).set_index("id")


@pytest.mark.parametrize("name", list(SC))
def test_dec_branch_known_answer_and_recount(scen, name):
    w = scen(name)
    want = SC[name][1]
    assert W.own_code(w["inp"]["rv"], w["inp"]["tp"], {**w["inp"]["F"], "DX-LVL": W.lvl(w["inp"]["d"], w["inp"]["F"]["S-AM"], w["inp"]["F"]["S-RCK"])}) == want       # премисса мира, свой счёт
    d = w["t"]["dec"].set_index("id")
    assert d.at["AM-DEC", "value"] == "AM-DEC-" + want
    assert d.at["ответ Ж-268", "value"] == ("да" if want == "1" else "нет")
    assert W.own_problems(w["t"], w["inp"]) == []


def test_dec_texts_follow_section_6_6(scen):
    tx = {n: str(scen(n)["t"]["dec"].set_index("id").at["AM-DEC", "text"]) for n in SC}
    assert "скорость памяти по обороту не улучшила S-RCK на D_M" in tx["d5"]
    assert "выигрыш над S-RCK не от скорости памяти" in tx["d3x"] and "не лучше S-AMX" in tx["d3x"]
    assert "объясняется помесячным уровнем" in tx["d3l"] and "не лучше S-AMT" not in tx["d3l"]
    assert "эффект не связан с датами оборота: сдвинутая активность не хуже" in tx["d4"]
    assert "численно лучше S-RCK и всех контролей; не выполнено:" in tx["d2"] and "защита не пройдена" in tx["d2"].lower()
    assert "численно улучшила S-RCK сверх той же памяти, оборота как признака, сдвинутой активности и помесячного уровня" in tx["d1"]
    assert "предложение владельцу (класс A)" in tx["d1"]               # все четыре H подтверждены (p Холма N и SPA — свой счёт в test_..._recount)
    assert all("не заменяется без решения владельца" in v for v in tx.values())


def test_y5_excludes_best_period(scen):
    w = scen("y5")
    inp, tp = w["inp"], w["inp"]["tp"]
    lz, lb, pm = W.ql(inp["rv"], inp["F"]["S-AM"]), W.ql(inp["rv"], inp["F"]["S-RCK"]), W.periods(tp)
    best = min(pm, key=lambda p: (lz[pm[p]] - lb[pm[p]]).sum())
    assert best == "2023"
    k = ~pm[best]
    own = 100 * (lz[k] - lb[k]).sum() / lb[k].sum()
    assert own > 0 > 100 * (lz - lb).sum() / lb.sum()          # общий Δ < 0, без лучшего периода > 0
    g = w["t"]["guard"]
    r = g[(g["set"] == "к S-RCK") & (g["id"] == "У5-S")].iloc[0]
    assert r["value"] == pytest.approx(own, abs=1e-9) and not r["passed"] and best in r["condition"]
    assert not g[(g["set"] == "к S-RCK") & (g["id"] == "набор")].iloc[0]["passed"]


MUT = [("set_less_dec1", "d2", [("    if not bad:\n", "    if True:\n")]), ("no_lvl", "d3l", [('p["H-AM3"] and p["LVL"]', 'p["H-AM3"]')]), ("no_h_am4", "d4", [('    if not p["H-AM4"]:', "    if False:")]),
       ("no_h_am2_h_am3", "d3x", [('if not (p["H-AM2"] and p["H-AM3"] and p["LVL"]):', 'if not p["LVL"]:')]), ("h_am1_skipped", "d5", [('    if not p["H-AM1"]:', "    if False:")]),
       ("answer_yes_at_dec2", "d2", [('% ("; ".join(bad), cs, OWN), "нет"', '% ("; ".join(bad), cs, OWN), "да"')])]


@pytest.mark.parametrize("nm,name,pairs", MUT, ids=[m[0] for m in MUT])
def test_dec_mutation_caught(scen, monkeypatch, tmp_path, nm, name, pairs):     # мутант на тех же честных таблицах; ожидание — свой счёт
    w = scen(name)
    ok = _dec(w)
    want = "AM-DEC-" + SC[name][1]
    assert ok.at["AM-DEC", "value"] == want
    W.mutate(monkeypatch, "am_eval_gd", pairs, tmp_path)
    m = _dec(w)
    assert (m.at["AM-DEC", "value"], m.at["ответ Ж-268", "value"]) != (want, ok.at["ответ Ж-268", "value"])


def test_check_catches_decision_mutant_independently(scen, monkeypatch, tmp_path):     # `--check` сам не должен верить мутанту: независимый вывод AM-DEC в am_eval_chk
    w = scen("d3l")
    W.activate(w, monkeypatch)
    W.mutate(monkeypatch, "am_eval_gd", MUT[1][2], tmp_path)
    rep = tmp_path / "rep"
    rep.mkdir()
    E.write(rep, _copy(w, tmp_path), w["amdir"], w["rck"], w["rcd"], w["feat"])
    bad = E.check(rep, tmp_path / "CHECKPOINT.json", w["amdir"], w["rck"], w["rcd"], w["feat"])
    assert any("AM-DEC" in b for b in bad), bad


def _copy(w, tmp_path):
    p = tmp_path / "CHECKPOINT.json"
    p.write_text(w["cp"].read_text(encoding="utf-8"), encoding="utf-8")
    return p


def _verdict_bad(st, N) -> list:
    m = st[st["kind"] == "main"]
    ph = W.holm(m["p_dm"].to_numpy(), N)
    bad = []
    for (_, r), p in zip(m.iterrows(), ph):
        want = "численно не лучше" if not r["delta_pct"] < 0 else "лучше" if (p < .05 and r["p_spa_c"] < .05) else "численно лучше"
        bad += [(r["base"], r["verdict"][:30], want)] * (not r["verdict"].startswith(want))
    return bad


@pytest.fixture
def stats_inputs(scen):
    w = scen("d1")
    ls = T.losses(w["inp"]["rv"], w["inp"]["F"])
    return w, ls, T.spa_blocks(ls), np.asarray(w["inp"]["d"] >= W.ACT)


def _st(si, N=877, Nw=3459, spa=None):
    w, ls, spa0, act = si
    return T.stats(w["inp"]["rv"], w["inp"]["tp"], ls, spa or spa0, N, Nw, act)


def _spa_fail(si):
    spa = {k: dict(v) for k, v in si[2].items()}
    spa["a"]["p_c"] = spa["b"]["p_c"] = 0.5                 # H-AM1, H-AM2: p SPA ≥ 0,05 при крошечном p Холма
    return spa


def test_confirmed_needs_holm_and_spa_both(stats_inputs):     # «подтверждено» только при p Холма (N) < 0,05 И p SPA < 0,05 (разд. 6.3, 6.5)
    st = _st(stats_inputs)
    m = st[st["kind"] == "main"].set_index("base")
    assert _verdict_bad(st, 877) == [] and m.at["S-RCK", "verdict"].startswith("лучше S-RCK; подтверждено")
    s2 = _st(stats_inputs, spa=_spa_fail(stats_inputs)).query("kind == 'main'").set_index("base")
    assert s2.at["S-RCK", "p_spa_c"] == 0.5 and s2.at["S-RCK", "verdict"].startswith("численно лучше S-RCK; не подтверждено") and s2.at["S-AMX", "verdict"].startswith("лучше S-AMX; подтверждено")
    big = _st(stats_inputs, N=10 ** 120, Nw=10 ** 121).query("kind == 'main'")           # N огромен: p Холма = 1 при p SPA = 0
    assert (big["p_holm_N"] == 1.0).all() and big["verdict"].str.startswith("численно лучше").all() and big["verdict"].str.contains("не подтверждено").all()


@pytest.mark.parametrize("nm,pairs", [("or", [("p_holm < S.ALPHA and p_spa < S.ALPHA", "p_holm < S.ALPHA or p_spa < S.ALPHA")]), ("no_spa", [("p_holm < S.ALPHA and p_spa < S.ALPHA", "p_holm < S.ALPHA")]),
                                       ("no_holm", [("p_holm < S.ALPHA and p_spa < S.ALPHA", "p_spa < S.ALPHA")]), ("flip_sign", [("    if not delta < 0:", "    if not delta > 0:")])])
def test_verdict_mutation_caught(stats_inputs, monkeypatch, tmp_path, nm, pairs):
    W.mutate(monkeypatch, "am_eval_tab", pairs, tmp_path)
    cases = [(_st(stats_inputs), 877), (_st(stats_inputs, spa=_spa_fail(stats_inputs)), 877), (_st(stats_inputs, N=10 ** 120, Nw=10 ** 121), 10 ** 120)]
    assert any(_verdict_bad(st, N) for st, N in cases)
