"""S-TA-EVAL, тестировщик (лист TA-EVAL, E.G1/E.G2/E.G3): оценка на подставном мире (tests/ta_eval_world.py) с известным ответом: π рядов = σ(logit π_RCK + сдвиг·(2h − 1)), X1 = combine(M, C, π), F = X1·e^β при on.
Счёт — свой (QLIKE, Δ, Холм N = 877 / 3459 из СВОЕГО ключа, периоды, DX-LVL разд. 6.1, формулировки, TA-DEC), код автора не вызывается для проверки себя (№ 172). Боевые файлы не читаются и не пишутся (sha до/после)."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

import ta_eval_world as W
from models_v2.s18 import ta_eval as E
from models_v2.s18 import ta_eval_cfg as C

MARK = "# исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра X1, NTP, W3, Б10, К2, N3.4, N3.6, S-RCK, S-RCD"


@pytest.fixture(scope="module", autouse=True)
def real_untouched():
    before = W.real_state()
    yield
    assert W.real_state() == before, "боевые S_TA_* / ключи S.TA.eval, S.TA.SYN изменены тестом (№ 145)"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    w = W.build(tmp_path_factory.mktemp("ta_eval"), mp)
    W.activate(w, mp)
    w["inp"] = E.load_inputs(**W.kw(w))
    w["t"] = E.compute(w["inp"])
    yield w
    mp.undo()


def test_independent_recount_of_everything(world):
    assert W.own_problems(world["t"], world["inp"], world) == []


def test_known_answer_signs_and_premises(world):     # знак Δ (№ 125): S-TA лучше всех контролей; TAP сдвинут против цели — хуже S-RCK (минус — лучше)
    inp, tb = world["inp"], world["t"]["table"].set_index("series")
    q = {k: W.ql(inp["rv"], v).mean() for k, v in inp["F"].items()}
    assert q["S-TA"] < q["S-TAC"] < q["S-RCK"] and q["S-TA"] < q["S-TAX"] < q["S-RCK"] < q["S-TAP"] and q["S-TA"] < q["DX-LVL"] < q["S-RCK"]
    assert tb.at["S-TA", "d_S-RCK_pct"] == pytest.approx(100 * (q["S-TA"] - q["S-RCK"]) / q["S-RCK"], abs=1e-9) and tb.at["S-TA", "d_S-RCK_pct"] < 0
    assert tb.at["S-TAP", "d_S-RCK_pct"] > 0 and tb.at["S-RCK", "d_S-RCK_pct"] == 0.0
    assert list(tb.index)[:11] == list(C.SHOWN) and tb.at["DX-LVL", "role"].startswith("diagnostic")


def test_qlike_is_plain_mean_over_all_dates_not_mean_of_annual(world):     # № 160
    inp, tp = world["inp"], world["inp"]["tp"]
    for k in ("S-TA", "S-RCK"):
        l = W.ql(inp["rv"], inp["F"][k])
        assert abs(pd.Series(l).groupby(tp.year.to_numpy()).mean().mean() / l.mean() - 1) > 1e-4          # мир различает: годы неравной длины
        assert world["t"]["table"].set_index("series").at[k, "qlike"] == pytest.approx(l.mean(), rel=1e-12)
    assert (world["t"]["table"]["n"] == 2198).all() and (world["t"]["stats"].query("kind == 'main'")["n"] == 2198).all()


def test_holm_n_from_own_key_not_rows_not_max(world):     # № 103, № 178: у чужого ключа S.IV.registered n = 900 больше
    assert (world["inp"]["N"], world["inp"]["N_wide"]) == (877, 3459)
    assert json.loads(world["cp"].read_text(encoding="utf-8"))["S.IV.registered"]["n"] == 900
    m = world["t"]["stats"].query("kind == 'main'")
    assert len(m) == 10 and set(m["n_holm"]) == {877} and set(m["n_holm_wide"]) == {3459} and set(m["m_family"]) == {10.0} and list(m["base"]) == list(C.FAM)
    assert not np.allclose(m["p_holm_N"], W.holm(m["p_dm"].to_numpy(), len(m)), rtol=1e-6, atol=0)      # N по строкам дал бы другое


def test_years_identity_halves_and_slices(world):
    y, inp = world["t"]["years"], world["inp"]
    for (s, b, kd), g in y[(y["base"] != "-") & y["kind"].isin(("period", "half"))].groupby(["series", "base", "kind"]):
        assert abs(g["contrib_pct"].sum() - g["delta_total_pct"].iloc[0]) < 1e-12
    assert sorted(y[(y["series"] == "S-TA") & (y["base"] == "S-RCK") & (y["kind"] == "half")]["n"].tolist()) == [1010, 1188] and world["t"]["identity"] < 1e-12
    lz, lb = W.ql(inp["rv"], inp["F"]["S-TA"]), W.ql(inp["rv"], inp["F"]["S-RCK"])
    sl = y[(y["series"] == "S-TA") & (y["base"] == "S-RCK") & (y["kind"] == "slice")].set_index("period")
    k = ~(inp["tp"] == pd.Timestamp("2022-02-24"))
    assert sl.at["no_day 2022-02-24", "delta_pct"] == pytest.approx(100 * (lz - lb)[k].sum() / lb[k].sum(), abs=1e-9) and sl.at["no_day 2022-02-24", "n"] == 2197
    assert sl.at["trim K=22", "delta_pct"] == pytest.approx(W.trim(lz, lb), abs=1e-9) and sl.at["trim K=22", "n"] == 2154
    s = world["inp"]["s"]
    assert sl.at["state N (s=0)", "n"] == (s == 0).sum() and sl.at["state E (s=1)", "delta_pct"] == pytest.approx(100 * (lz - lb)[s == 1].sum() / lb[s == 1].sum(), abs=1e-9)
    top = y[y["kind"] == "top22"]
    assert len(top) == 22 and set(top["period"]) == {str(inp["tp"][i].date()) for i in np.argsort(-np.abs(lz - lb), kind="stable")[:22]}


def test_change_known_answer(world):     # разд. 6.4: π_v − π_RCK и ln(F_v/F_RCK) на D_M и по состояниям — известный ответ мира
    w, c = world, world["t"]["change"].set_index(["variant", "item", "scope", "key"])["value"]
    for v, k in (("S-TA", "ta"), ("S-TAP", "tap")):
        pi = w["frames"][v]["pi"].to_numpy() - w["pi0"]
        lf = np.log(w["frames"][v]["F"].to_numpy() / w["F0"])
        for item, x in (("pi - pi_S-RCK", pi), ("ln(F/F_S-RCK)", lf)):
            for sc, m in (("D_M", np.ones(len(x), bool)), ("state N (s=0)", w["inp"]["s"] == 0)):
                assert c[(v, item, sc, "sd")] == pytest.approx(np.std(x[m]), abs=1e-12)
                assert c[(v, item, sc, "share_abs_gt_1pct")] == pytest.approx(np.mean(np.abs(x[m]) > 0.01), abs=1e-12)
                assert c[(v, item, sc, "q50")] == pytest.approx(np.median(x[m]), abs=1e-12)
    assert abs(c[("S-TA", "split_lnF", "D_M", "share_sum_gap")]) < 1e-9 and c[("S-TA", "split_lnF", "D_M", "share_level")] > 0


def test_dx_lvl_is_monthly_logit_shift_with_frozen_beta(world):     # разд. 6.1: π сдвинут на среднее логит-разности месяца; X1, β — как у S-TA (не F_rck·exp(среднее ln F))
    inp, w = world["inp"], world
    assert np.allclose(inp["F"]["DX-LVL"], W.lvl(w, w["frames"]["S-TA"]["pi"].to_numpy(), w["pi0"]), rtol=1e-12, atol=0)
    old = w["F0"] * np.exp(pd.Series(np.log(w["frames"]["S-TA"]["F"].to_numpy() / w["F0"])).groupby(np.asarray(w["d"].year * 100 + w["d"].month)).transform("mean").to_numpy())
    assert not np.allclose(inp["F"]["DX-LVL"], old, rtol=1e-6, atol=0)          # мир различает формулу «по ln F» и формулу разд. 6.1
    assert len(set(np.asarray(w["d"].year * 100 + w["d"].month))) > 100         # много месяцев: помесячность различима


def test_params_known_answer(world):     # alpha в мире всегда 0,02; b = 0; ā = 1
    p = world["t"]["params"]
    d = p[(p["kind"] == "alpha_days") & (p["key"] == "0.02")]
    assert (d["value"] == 1.0).all() and len(d) == 8
    tx = p[(p["variant"] == "S-TAX") & (p["item"] == "share b != 0")]
    assert tx["value"].iloc[0] == 0.0


def test_write_check_and_key_contents(world, tmp_path, monkeypatch):
    W.activate(world, monkeypatch)
    cp, rep = tmp_path / "CHECKPOINT.json", tmp_path / "rep"
    cp.write_text(world["cp"].read_text(encoding="utf-8"), encoding="utf-8")
    rep.mkdir()
    t = E.write(rep, cp, world["tadir"], world["rck"], world["rcd"])
    assert sorted(p.name for p in rep.iterdir()) == sorted(E.OUTS) and len(E.OUTS) == 10
    assert all((rep / n).read_text(encoding="utf-8").startswith(MARK) for n in E.OUTS)          # первая строка отчёта — пометка (разд. 6.5)
    k = json.loads(cp.read_text(encoding="utf-8"))[C.KEY]
    assert (k["n_holm"], k["n_holm_wide"], k["m_family"], k["boot"], k["boot_block"], k["boot_seed"], k["lag_main"], k["ktrim"]) == (877, 3459, 10, 10000, 20, 0, 8, 22)
    assert (k["decision"], k["answer"], k["h_ta1"], k["lvl"]) == ("TA-DEC-1", "да", True, True)
    assert {n: hashlib.sha256((rep / n).read_bytes()).hexdigest() for n in E.OUTS} == k["outputs"] and t["dec"].set_index("id").at["TA-DEC", "value"] == "TA-DEC-1"
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [cp, *rep.iterdir()]}
    assert E.check(rep, cp, world["tadir"], world["rck"], world["rcd"]) == [] and E.check_dec(rep, cp, world["tadir"], world["rck"], world["rcd"]) == []
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [cp, *rep.iterdir()]} == sha        # --check только читает
    with pytest.raises(SystemExit, match="уже есть"):
        E.write(rep, cp, world["tadir"], world["rck"], world["rcd"])
