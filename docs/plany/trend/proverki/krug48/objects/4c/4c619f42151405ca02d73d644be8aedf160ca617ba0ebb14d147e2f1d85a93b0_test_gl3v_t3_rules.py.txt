"""T3-T: правило выбора R1–R9 карточки (разд. 4): пороги R2 (сдвиг каждого на шаг ловится), R1c, tie-break commit,
post.compare известным ответом, плато R6 (8 соседей, по одной оси)."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t3_helpers import caught, mutant, patch_params, real

P, S, F, K = real("post"), real("stage"), real("fstage"), real("kstage")

OK = {"gain_pct": 2.0, "years_better": 4, "worst_year_pct": -1.0, "tickers_better": 12, "dm_nw_p1": 0.05, "seeds_all_better": True}
# (поле, значение на самой границе — принято, значение сразу за границей — отклонено), карточка R2 (а)…(д)
EDGES = [("gain_pct", 1.0, 0.999), ("years_better", 3, 2), ("tickers_better", 10, 9), ("dm_nw_p1", 0.0999, 0.10),
         ("worst_year_pct", -4.99, -5.01), ("seeds_all_better", None, False)]


def check_r2(mod):
    assert mod.r2_pass(OK)
    for field, edge, beyond in EDGES:
        assert mod.r2_pass({**OK, field: edge}), f"R2: {field}={edge} должно приниматься"
        assert not mod.r2_pass({**OK, field: beyond}), f"R2: {field}={beyond} должно отклоняться"
    return True


def test_r2_thresholds_known_answers():
    assert check_r2(P)
    assert P.r2_pass({**OK, "gain_pct": 1.0, "years_better": 3, "tickers_better": 10, "dm_nw_p1": 0.099})


R2_MUT = {
    "gain_1.0_to_1.5": ('m["gain_pct"] >= 1.0', 'm["gain_pct"] >= 1.5'), "gain_1.0_to_0.5": ('m["gain_pct"] >= 1.0', 'm["gain_pct"] >= 0.5'),
    "years_3_to_4": ('m["years_better"] >= 3', 'm["years_better"] >= 4'), "years_3_to_2": ('m["years_better"] >= 3', 'm["years_better"] >= 2'),
    "tickers_10_to_11": ('m["tickers_better"] >= 10', 'm["tickers_better"] >= 11'), "tickers_10_to_9": ('m["tickers_better"] >= 10', 'm["tickers_better"] >= 9'),
    "dm_010_to_005": ('m["dm_nw_p1"] < 0.10', 'm["dm_nw_p1"] < 0.05'), "dm_010_to_015": ('m["dm_nw_p1"] < 0.10', 'm["dm_nw_p1"] < 0.15'),
    "worst_5_to_3": ('m["worst_year_pct"] > -5.0', 'm["worst_year_pct"] > -3.0'), "worst_5_to_8": ('m["worst_year_pct"] > -5.0', 'm["worst_year_pct"] > -8.0'),
    "seeds_ignored": ('(m["seeds_all_better"] is not False)', "True"),
    "seeds_none_rejected": ('(m["seeds_all_better"] is not False)', '(m["seeds_all_better"] is True)'),
}


@pytest.mark.parametrize("tag", sorted(R2_MUT))
def test_r2_mutant_caught(tag):
    assert caught(check_r2, mutant("post", R2_MUT[tag], tag=tag)), f"сдвиг порога {tag} не пойман"


def test_r2_worst_year_exactly_minus_five_is_allowed():
    assert P.r2_pass({**OK, "worst_year_pct": -5.0})


def test_r1c_s2c_one_percent_boundary():
    v = S.verdict
    assert v("R1c", {"D1_cand": 1.01, "D1_base": 1.0}) == "accept"
    assert v("R1c", {"D1_cand": 1.0101, "D1_base": 1.0}) == "reject"
    assert v("R1c", {"D1_cand": 0.7, "D1_base": 1.0}) == "accept"
    assert v("R1", {"D1_cand": 9.0, "D1_base": 1.0}) == "accept", "R1: корректность принимается независимо от знака эффекта"
    assert v("R2", {**OK, "D1_cand": 1.0, "D1_base": 1.0}) == "accept" and v("R2", {**OK, "gain_pct": 0.5}) == "reject"
    for tag, rep in {"two_percent": ("1.01 * m", "1.02 * m"), "zero": ("1.01 * m", "1.0 * m")}.items():
        mod = mutant("stage", rep, tag=f"r1c_{tag}")
        assert caught(lambda: _r1c(mod)), tag


def _r1c(mod):
    assert mod.verdict("R1c", {"D1_cand": 1.01, "D1_base": 1.0}) == "accept"
    assert mod.verdict("R1c", {"D1_cand": 1.0101, "D1_base": 1.0}) == "reject"


def _world_frames(kb, kc, seeds=(42, 43, 44), n_t=17):
    """Кадры прогнозов f = rv·k на 17 бумагах × 2017–2021 × 40 дат; kc зависит от (бумага, год)."""
    rng = np.random.default_rng(5)
    d = pd.DatetimeIndex(np.concatenate([pd.bdate_range(f"{Y}-01-04", periods=40).to_numpy() for Y in range(2017, 2022)]))
    rows = []
    for i in range(n_t):
        rv = np.exp(-8 + 0.4 * rng.normal(size=len(d)))
        rows.append(pd.DataFrame({"date": d, "ticker": f"T{i:02d}", "rv": rv, "k_b": kb, "k_c": [kc(i, y.year) for y in d]}))
    L = pd.concat(rows, ignore_index=True)
    mk = lambda col: pd.DataFrame({"date": L["date"], "ticker": L["ticker"], "rv": L["rv"], "f": L["rv"] * L[col]})
    return L, {s: mk("k_b") for s in seeds}, {s: mk("k_c") for s in seeds}


def check_compare(mod):
    kc = lambda i, y: 2.5 if y == 2019 else (3.0 if i < 3 else 1.5)  # 2019 хуже у всех; бумаги 0–2 хуже всегда; D1 в целом лучше
    L, base, cand = _world_frames(2.0, kc)
    m = mod.compare(base, cand, 5)
    q = lambda k: 1.0 / k + np.log(k) - 1.0
    L["qb"], L["qc"] = q(L["k_b"]), q(L["k_c"])
    L["y"] = L["date"].dt.year
    yb, yc = L.groupby("y")["qb"].mean(), L.groupby("y")["qc"].mean()
    tb, tc = L.groupby("ticker")["qb"].mean(), L.groupby("ticker")["qc"].mean()
    assert m["D1_base"] == pytest.approx(yb.mean(), rel=1e-12) and m["D1_cand"] == pytest.approx(yc.mean(), rel=1e-12)
    assert m["gain_pct"] == pytest.approx((1 - yc.mean() / yb.mean()) * 100, rel=1e-9)
    assert m["years_better"] == int((yc < yb).sum()) == 4
    assert m["worst_year_pct"] == pytest.approx(((1 - yc / yb) * 100).min(), rel=1e-9)
    assert m["tickers_better"] == int((tc < tb).sum()) == 14
    assert m["seeds_all_better"] is True and 0.0 <= m["dm_nw_p1"] <= 1.0
    return True


def test_compare_known_answer_and_mutants():
    assert check_compare(P)
    muts = {"swap_gain": ('evalq.rel_adv(d1["_c"], d1["_b"])', 'evalq.rel_adv(d1["_b"], d1["_c"])'),
            "tickers_sign": ('(bt["_c"] < bt["_b"])', '(bt["_c"] > bt["_b"])'),
            "years_base": ('yg = (1 - by["_c"] / by["_b"]) * 100', 'yg = (1 - by["_b"] / by["_c"]) * 100'),
            "period": ("YEARS = range(2017, 2022)", "YEARS = range(2017, 2021)")}
    for tag, rep in muts.items():
        assert caught(check_compare, mutant("post", rep, tag=f"cmp_{tag}")), tag


def test_compare_seed_rule_known():
    kc = lambda i, y: 1.5
    L, base, cand = _world_frames(2.0, kc)
    cand[44] = base[44].copy()  # seed 44: кандидат не лучше базы
    assert P.compare(base, cand, 5)["seeds_all_better"] is False
    assert P.compare(base, {42: cand[42]}, 5)["seeds_all_better"] is None, "не парные seeds: условие (д) не проверяется"


def _write_dec(tmp, h, recs):
    (tmp / f"decisions_h{h}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def check_commit(mod, tmp):
    """R2 tie-break: два принятых с разницей < 0,5 п.п. → более простой; ровно 0,5 → лучший; одна ступень — максимум."""
    mod.DOC = tmp
    acc = lambda cfg, g: {"cfg": cfg, "h": 1, "cand_chain": f"T3.{cfg}", "chain": {"verdict": "accept", "gain_pct": g}}
    for gains, want in (((3.0, 2.7), "S5b"), ((3.0, 2.5), "S5c"), ((3.0, 1.0), "S5c")):
        _write_dec(tmp, 1, [acc("S5c", gains[0]), acc("S5b", gains[1])])
        (tmp / "chain_h1.json").unlink(missing_ok=True)
        mod.commit(1, ["S5b", "S5c"])
        ch = json.loads((tmp / "chain_h1.json").read_text())
        assert ch["accepted"][-1]["chosen"] == want, f"{gains}: принята {ch['accepted'][-1]['chosen']}, ожидалась {want}"
        assert ch["base_cfg"] == f"T3.{want}"
    assert ch["spec"]["split"] == "P" and ch["spec"]["refit"] == 1.1, "принятая S5c меняет спецификацию цепочки"
    _write_dec(tmp, 1, [{**acc("S5c", 3.0), "chain": {"verdict": "reject", "gain_pct": 9.0}}, acc("S5b", 0.2)])
    (tmp / "chain_h1.json").unlink()
    mod.commit(1, ["S5b", "S5c"])
    assert json.loads((tmp / "chain_h1.json").read_text())["accepted"][-1]["chosen"] == "S5b", "отклонённая ступень не принимается"
    return True


def test_commit_tie_break_and_reject(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DOC", S.DOC)
    assert check_commit(S, tmp_path)
    for tag, rep in {"tie_1": ("cands[0][0] - cands[1][0] < 0.5", "cands[0][0] - cands[1][0] < 1.0"),
                     "tie_0": ("cands[0][0] - cands[1][0] < 0.5", "cands[0][0] - cands[1][0] < 0.0"),
                     "max_cx": ("pick = min(cands[:2], key=lambda t: _cx(t[1]))", "pick = max(cands[:2], key=lambda t: _cx(t[1]))"),
                     "accept_all": ('if m["verdict"] == "accept":', "if True:")}.items():
        d = tmp_path / tag
        d.mkdir()
        assert caught(check_commit, mutant("stage", rep, tag=f"commit_{tag}"), d), f"{tag} не пойман"


def test_k_commit_tie_break_prefers_simpler(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DOC", tmp_path)
    recs = [{"cfg": k, "h": 1, "chain": {"verdict": "accept", "gain_pct": g}} for k, g in (("K1", 4.0), ("K5", 4.4), ("K2", 0.0))]
    recs[2]["chain"]["verdict"] = "reject"
    recs += [{"cfg": k, "h": 1, "chain": {"verdict": "reject", "gain_pct": 0.0}} for k in ("K1p", "K3", "K4", "K6")]
    _write_dec(tmp_path, 1, recs)
    K.commit(1)
    assert json.loads((tmp_path / "chain_h1.json").read_text())["k"] == "K1", "разница 0,4 < 0,5: простой K1 вместо K5"
    recs[1]["chain"]["gain_pct"] = 4.6
    _write_dec(tmp_path, 1, recs)
    (tmp_path / "chain_h1.json").unlink()
    K.commit(1)
    assert json.loads((tmp_path / "chain_h1.json").read_text())["k"] == "K5"


def test_plateau_neighbors_one_axis_known_answers(monkeypatch):
    base = patch_params(monkeypatch, num_leaves=30, min_child_samples=10, learning_rate=0.1, colsample_bytree=0.6)
    spec = {"hp_by_year": {"2019": {"num_leaves": 12, "reg_lambda": 2.0}}}
    want = {("num_leaves", 1): 45, ("num_leaves", -1): 20, ("min_child_samples", 1): 20, ("min_child_samples", -1): 5,
            ("learning_rate", 1): 0.15, ("learning_rate", -1): 0.1 / 1.5, ("colsample_bytree", 1): 0.8, ("colsample_bytree", -1): 0.4}
    for (axis, sign), v in want.items():
        f, kind = {"num_leaves": (1.5, "mul"), "min_child_samples": (2.0, "mul"), "learning_rate": (1.5, "mul"), "colsample_bytree": (0.2, "add")}[axis]
        nb = F.neighbor(spec, 1, axis, f, kind, sign)["hp_by_year"]
        assert nb["2017"][axis] == pytest.approx(v), (axis, sign)
        for ax in base.keys() & {a for a, _, _ in F.NB} - {axis}:
            assert nb["2017"][ax] == pytest.approx(base[ax]), "сосед изменил другую ось"
        assert nb["2019"]["reg_lambda"] == 2.0, "ось вне плато потеряна"
    assert F.neighbor(spec, 1, "num_leaves", 1.5, "mul", 1)["hp_by_year"]["2019"]["num_leaves"] == 18
    assert [a for a, _, _ in F.NB] == ["num_leaves", "min_child_samples", "learning_rate", "colsample_bytree"]
