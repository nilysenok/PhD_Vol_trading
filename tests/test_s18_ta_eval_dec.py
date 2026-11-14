"""S-TA-EVAL, тестировщик: TA-DEC по порядку разд. 6.6 и формулировки (6.5) на подставных мирах с известным ответом; мутации (аналог TA-M15 для оценки): TA-DEC-1 без набора А/Б, без LVL, без H-TA4, без H-TA2/H-TA3, порядок H-TA1,
ответ «да» не при TA-DEC-1; «подтверждено» при p ≥ 0,05 (Холм N = 877 или SPA); знак/слова (№ 125). Ожидаемый код — свой счёт (tests/ta_eval_world.py: own_code), не код автора (№ 172). Мутанты — копии исходников в tmp (или TA_MUT_DIR)."""
import numpy as np
import pandas as pd
import pytest

import ta_eval_world as W
from models_v2.s18 import ta_eval as E
from models_v2.s18 import ta_eval_gd as GD
from models_v2.s18 import ta_eval_par as PAR
from models_v2.s18 import ta_eval_tab as T


def _lev(d, tp, h):     # S-TA = помесячный уровень (≈ DX-LVL) плюс слабая вредная условная часть
    mo = np.asarray(d.year * 100 + d.month)
    base = pd.Series(0.6 * (2 * h - 1)).groupby(mo).transform("mean").to_numpy()
    return base - 0.05 * (2 * h - 1)


def _y5(d, tp, h):      # S-TA лучше S-RCK только в 2023, в остальных годах слегка хуже
    return np.where(tp.year.to_numpy() == 2023, 1.5, -0.05) * (2 * h - 1)


def _y18(d, tp, h):     # защита: в 2018 S-TA совпадает с S-RCK (Δ = 0), иначе как в базовом мире
    return np.where(tp.year.to_numpy() == 2018, 0.0, 0.8) * (2 * h - 1)


SC = {"d1": ({}, "1"), "d5": (dict(sh={"ta": -0.8}), "5"), "d3x": (dict(sh={"tax": 1.2}), "3"), "d3c": (dict(sh={"tac": 1.2}), "3"), "d4": (dict(sh={"tap": 1.2}), "4"),
      "d3l": (dict(sh={"ta": _lev, "tac": 0.0, "tax": 0.0, "tap": -0.1}), "3"), "d2": (dict(sh={"ta": _y5, "tac": -0.1, "tax": -0.1, "tap": -0.1}), "2")}
_cache = {}


@pytest.fixture
def scen(tmp_path_factory):
    def get(name):
        if name not in _cache:
            mp = pytest.MonkeyPatch()
            w = W.build(tmp_path_factory.mktemp("ta_dec_" + name), mp, **SC[name][0], noise=0.0 if name in ("d2", "d3l") else None)         # шум не нужен там, где важен слабый условный выигрыш над DX-LVL / в 2023
            W.activate(w, mp)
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
    F = W.series(w, w["inp"])
    assert W.own_code(w["inp"]["rv"], w["inp"]["tp"], F) == want       # премисса мира, свой счёт
    d = w["t"]["dec"].set_index("id")
    assert d.at["TA-DEC", "value"] == "TA-DEC-" + want and d.at["ответ Ж-269", "value"] == ("да" if want == "1" else "нет")
    assert W.own_problems(w["t"], w["inp"], w) == []


def test_dec_texts_follow_section_6_6(scen):
    tx = {n: str(scen(n)["t"]["dec"].set_index("id").at["TA-DEC", "text"]) for n in SC}
    assert "скорость доверия по обороту не улучшила S-RCK на D_M" in tx["d5"]
    assert "выигрыш над S-RCK не от зависимости скорости от активности" in tx["d3x"] and "не лучше S-TAX" in tx["d3x"] and "не лучше S-TAC" not in tx["d3x"]
    assert "не лучше S-TAC" in tx["d3c"] and "не лучше S-TAX" not in tx["d3c"]
    assert "объясняется помесячным уровнем" in tx["d3l"]
    assert "эффект не связан с датами оборота: сдвинутая активность не хуже" in tx["d4"]
    assert "численно лучше S-RCK и всех контролей; не выполнено:" in tx["d2"] and "защита не пройдена" in tx["d2"].lower()
    assert "численно улучшила S-RCK сверх средней скорости, активности как признака, сдвинутой активности и помесячного уровня" in tx["d1"]
    assert "предложение владельцу (класс A)" in tx["d1"]
    assert all("не заменяется без решения владельца" in v for v in tx.values())


BIG = 10 ** 300         # p_dm S-TA к базам — 1e-85…1e-265 (сильный эффект мира): N = 10^120 их не обнуляет, 10^300 — делает p Холма = 1


def _dec_big_n(w, N=BIG):
    """TA-DEC на тех же таблицах, но с N Холма огромным: числа те же (все H выполнены), подтверждения нет (p Холма = 1)."""
    ls = T.losses(w["inp"]["rv"], w["inp"]["F"])
    st = T.stats(w["inp"]["rv"], w["inp"]["tp"], ls, T.spa_blocks(ls), N, N)
    t = w["t"]
    return GD.dec_rows(t["table"], t["guard"], st, {}).set_index("id")


def test_dec1_numeric_without_confirmation_has_no_owner_proposal(scen):     # TA-DEC-1 при p Холма ≥ 0,05: «численно», без «предложения владельцу» (разд. 6.5, 6.6)
    d = _dec_big_n(scen("d1"))
    assert d.at["TA-DEC", "value"] == "TA-DEC-1" and d.at["ответ Ж-269", "value"] == "да"
    tx = str(d.at["TA-DEC", "text"])
    assert "не подтверждены" in tx and "предложение владельцу" not in tx and not d.loc[["подтверждение H-TA%d" % i for i in (1, 2, 3, 4)], "passed"].any()


def test_y5_excludes_best_period(scen):
    w = scen("d2")
    inp, tp = w["inp"], w["inp"]["tp"]
    lz, lb, pm = W.ql(inp["rv"], inp["F"]["S-TA"]), W.ql(inp["rv"], inp["F"]["S-RCK"]), W.periods(tp)
    best = min(pm, key=lambda p: (lz[pm[p]] - lb[pm[p]]).sum())
    assert best == "2023"
    own = 100 * (lz[~pm[best]] - lb[~pm[best]]).sum() / lb[~pm[best]].sum()
    assert own > 0 > 100 * (lz - lb).sum() / lb.sum()          # общий Δ < 0, без лучшего периода > 0
    g = w["t"]["guard"]
    r = g[(g["set"] == "к S-RCK") & (g["id"] == "У5-S")].iloc[0]
    assert r["value"] == pytest.approx(own, abs=1e-9) and not r["passed"] and best in r["condition"]
    assert not g[(g["set"] == "к S-RCK") & (g["id"] == "набор")].iloc[0]["passed"]


def test_y3_2018_gate_known_answer(scen):     # У3-S: 2018 Δ ≤ +1 %: у S-TA с первого дня Δ к S-RCK (нулевого отрезка нет) — в мире Δ(2018) = 0 и условие выполнено
    w = scen("d1")
    g = w["t"]["guard"]
    r = g[(g["set"] == "к S-RCK") & (g["id"] == "У3-S")].iloc[0]
    lz, lb, y = W.ql(w["inp"]["rv"], w["inp"]["F"]["S-TA"]), W.ql(w["inp"]["rv"], w["inp"]["F"]["S-RCK"]), w["inp"]["tp"].year.to_numpy()
    assert r["value"] == pytest.approx(100 * (lz[y == 2018].mean() - lb[y == 2018].mean()) / lb[y == 2018].mean(), abs=1e-9) and bool(r["passed"]) == (r["value"] <= 1.0)


MUT = [("set_less_dec1", "d2", [("    if not bad:\n", "    if True:\n")]), ("no_lvl", "d3l", [('p["H-TA3"] and p["LVL"]', 'p["H-TA3"]')]), ("no_h_ta4", "d4", [('    if not p["H-TA4"]:', "    if False:")]),
       ("no_h_ta2_h_ta3", "d3x", [('if not (p["H-TA2"] and p["H-TA3"] and p["LVL"]):', 'if not p["LVL"]:')]), ("h_ta1_skipped", "d5", [('    if not p["H-TA1"]:', "    if False:")]),
       ("answer_yes_at_dec2", "d2", [('"; ".join(bad), cs, OWN), "нет"', '"; ".join(bad), cs, OWN), "да"')]), ("answer_no_at_dec1", "d1", [('% (cs, OWN), "да"', '% (cs, OWN), "нет"')]),
       ]


@pytest.mark.parametrize("nm,name,pairs", MUT, ids=[m[0] for m in MUT])
def test_dec_mutation_caught(scen, monkeypatch, tmp_path, nm, name, pairs):     # мутант на тех же честных таблицах; ожидание — свой счёт
    w = scen(name)
    ok = _dec(w)
    want = "TA-DEC-" + SC[name][1]
    assert ok.at["TA-DEC", "value"] == want
    W.mutate(monkeypatch, "ta_eval_gd", pairs, tmp_path)
    m = _dec(w)
    assert (m.at["TA-DEC", "value"], m.at["ответ Ж-269", "value"], str(m.at["TA-DEC", "text"])) != (want, ok.at["ответ Ж-269", "value"], str(ok.at["TA-DEC", "text"]))


CONF = 'r["delta_pct"] < 0 and r["p_holm_N"] < S.ALPHA and r["p_spa_c"] < S.ALPHA'


def _dec_spa_fail(w):
    """Те же таблицы при N = 877, но p SPA блока (а) и (б) = 0,5: H-TA1, H-TA2 не подтверждены при крошечном p Холма."""
    ls = T.losses(w["inp"]["rv"], w["inp"]["F"])
    spa = {k: dict(v) for k, v in T.spa_blocks(ls).items()}
    spa["a"]["p_c"] = spa["b"]["p_c"] = 0.5
    t = w["t"]
    return GD.dec_rows(t["table"], t["guard"], T.stats(w["inp"]["rv"], w["inp"]["tp"], ls, spa, 877, 3459), {}).set_index("id")


CASES = {"big_n": _dec_big_n, "spa_fail": _dec_spa_fail}       # подтверждение требует И p Холма (N из ключа), И p SPA: каждый случай ловит свою мутацию
MUTC = [("ignores_p_holm", "big_n", 'r["delta_pct"] < 0 and r["p_spa_c"] < S.ALPHA'), ("p_holm_by_raw_p", "big_n", 'r["delta_pct"] < 0 and r["p_dm"] < S.ALPHA and r["p_spa_c"] < S.ALPHA'),
        ("ignores_p_spa", "spa_fail", 'r["delta_pct"] < 0 and r["p_holm_N"] < S.ALPHA')]


@pytest.mark.parametrize("nm,case,new", MUTC, ids=[m[0] for m in MUTC])
def test_confirmation_mutation_caught(scen, monkeypatch, tmp_path, nm, case, new):     # «подтверждено» в TA-DEC при p Холма ≥ 0,05 или p SPA ≥ 0,05
    w = scen("d1")
    ok = CASES[case](w)
    assert not ok.at["подтверждение H-TA1", "passed"] and "предложение владельцу" not in str(ok.at["TA-DEC", "text"]) and "не подтверждены" in str(ok.at["TA-DEC", "text"])
    W.mutate(monkeypatch, "ta_eval_gd", [(CONF, new)], tmp_path)
    m = CASES[case](w)
    assert m.at["подтверждение H-TA1", "passed"] and "предложение владельцу" in str(m.at["TA-DEC", "text"])


def _copy(w, tmp_path):
    p = tmp_path / "CHECKPOINT.json"
    p.write_text(w["cp"].read_text(encoding="utf-8"), encoding="utf-8")
    return p


def test_check_catches_decision_mutant_independently(scen, monkeypatch, tmp_path):     # `--check` сам не должен верить мутанту: независимый вывод TA-DEC в ta_eval_chk
    w = scen("d3l")
    W.activate(w, monkeypatch)
    W.mutate(monkeypatch, "ta_eval_gd", MUT[1][2], tmp_path)
    rep = tmp_path / "rep"
    rep.mkdir()
    E.write(rep, _copy(w, tmp_path), w["tadir"], w["rck"], w["rcd"])
    bad = E.check(rep, tmp_path / "CHECKPOINT.json", w["tadir"], w["rck"], w["rcd"])
    assert any("TA-DEC" in b for b in bad), bad          # мутант подменил и таблицу, и «свой» вывод check_dec (общий GD) — ловит только независимый p_dec в `check`
