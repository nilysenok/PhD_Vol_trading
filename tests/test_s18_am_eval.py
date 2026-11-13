"""S-AM-EVAL, тестировщик (лист AM-EVAL, E.G1/E.G2): оценка К2 на подставном мире (tests/am_eval_world.py) с известным ответом: ln F_k = ln F_RCK + e_k·sign(ln(RV/F)) на активных днях.
Счёт — свой (QLIKE, Δ, Холм N = 877 / 3459 из СВОЕГО ключа, периоды, DX-LVL, формулировки, AM-DEC), код автора не вызывается для проверки себя (№ 172). Боевые файлы не читаются и не пишутся (sha до/после)."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import am_eval_world as W
from models_v2.s18 import am_eval as E
from models_v2.s18 import am_eval_cfg as C

MARK = "# исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6, N3.4, N3.6, IV, Г1"


def _real():
    cp = C.CKPT
    return hashlib.sha256(cp.read_bytes()).hexdigest() if cp.exists() else None, sorted(p.name for p in C.REP.glob("S_AM_*")), sorted(p.name for p in C.AMDIR.glob("*")) if C.AMDIR.exists() else []


@pytest.fixture(scope="module", autouse=True)
def real_untouched():
    before = _real()
    yield
    assert _real() == before, "боевые CHECKPOINT / S_AM_* / AM/ изменены тестом (№ 145)"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    w = W.build(tmp_path_factory.mktemp("am_eval"), mp)
    w["inp"] = E.load_inputs(**W.kw(w))
    w["t"] = E.compute(w["inp"])
    yield w
    mp.undo()


def test_independent_recount_of_everything(world):
    assert W.own_problems(world["t"], world["inp"]) == []


def test_known_answer_signs_and_premises(world):     # знак Δ: S-AM лучше всех, минус — лучше (№ 125); премисса мира
    inp, tb = world["inp"], world["t"]["table"].set_index("series")
    q = {k: W.ql(inp["rv"], v).mean() for k, v in inp["F"].items()}
    assert q["S-AM"] < q["S-AMT"] < q["S-RCK"] and q["S-AM"] < q["S-AMX"] and q["S-AM"] < q["S-AMP"]
    assert tb.at["S-AM", "d_S-RCK_pct"] == pytest.approx(100 * (q["S-AM"] - q["S-RCK"]) / q["S-RCK"], abs=1e-9)
    assert tb.at["S-AM", "d_S-RCK_pct"] < 0
    assert tb.at["S-AMP", "d_S-RCK_pct"] > 0 and tb.at["S-AMT", "d_S-RCK_pct"] < 0      # AMP сдвинут против цели — хуже (плюс), AMT к цели — лучше (минус)
    assert tb.at["S-RCK", "d_S-RCK_pct"] == 0.0
    assert list(tb.index)[:11] == list(C.SHOWN)


def test_qlike_is_plain_mean_over_all_dates_not_mean_of_annual(world):     # № 160
    inp, tp = world["inp"], world["inp"]["tp"]
    for k in ("S-AM", "S-RCK"):
        l = W.ql(inp["rv"], inp["F"][k])
        annual = pd.Series(l).groupby(tp.year.to_numpy()).mean().mean()
        assert abs(annual / l.mean() - 1) > 1e-4          # мир различает: годы неравной длины
        assert world["t"]["table"].set_index("series").at[k, "qlike"] == pytest.approx(l.mean(), rel=1e-12)
    assert (world["t"]["table"]["n"] == 2198).all()


def test_holm_n_from_own_key_not_rows_not_max(world):     # № 103, № 178: у чужого ключа n = 900 больше
    assert (world["inp"]["N"], world["inp"]["N_wide"]) == (877, 3459)
    cp = json.loads(world["cp"].read_text(encoding="utf-8"))
    assert cp["S.IV.registered"]["n"] == 900
    m = world["t"]["stats"].query("kind == 'main'")
    assert len(m) == 10 and set(m["n_holm"]) == {877} and set(m["n_holm_wide"]) == {3459} and set(m["m_family"]) == {10.0}
    assert not np.allclose(m["p_holm_N"], W.holm(m["p_dm"].to_numpy(), len(m)), rtol=1e-6, atol=0)      # N по строкам дал бы другое


def test_years_identity_and_halves(world):
    y = world["t"]["years"]
    for (s, b, kd), g in y[(y["base"] != "-") & y["kind"].isin(("period", "half"))].groupby(["series", "base", "kind"]):
        assert abs(g["contrib_pct"].sum() - g["delta_total_pct"].iloc[0]) < 1e-12
    ns = y[(y["series"] == "S-AM") & (y["base"] == "S-RCK") & (y["kind"] == "half")]["n"].tolist()
    assert sorted(ns) == [1010, 1188]
    assert world["t"]["identity"] < 1e-12


def test_slices_known_answer(world):
    inp, y = world["inp"], world["t"]["years"]
    lz, lb = W.ql(inp["rv"], inp["F"]["S-AM"]), W.ql(inp["rv"], inp["F"]["S-RCK"])
    sl = y[(y["series"] == "S-AM") & (y["base"] == "S-RCK") & (y["kind"] == "slice")].set_index("period")
    k = ~(inp["tp"] == pd.Timestamp("2022-02-24"))
    assert sl.at["no_day 2022-02-24", "delta_pct"] == pytest.approx(100 * (lz - lb)[k].sum() / lb[k].sum(), abs=1e-9)
    assert sl.at["no_day 2022-02-24", "n"] == 2197
    act = np.asarray(inp["d"] >= W.ACT)
    assert sl.at["active d>=2020-08-03", "n"] == 1549 == act.sum()
    assert sl.at["trunc22_34dates", "n"] == 34
    assert sl.at["trim K=22", "delta_pct"] == pytest.approx(W.trim(lz, lb), abs=1e-9)


def test_change_known_answer(world):     # разд. 6.4: ln(F_am/F_rck) = 0,02·s на активных днях, ln C — то же, π на +0,01
    w, c = world, world["t"]["change"].set_index(["item", "scope", "key"])["value"]
    x, act = 0.02 * w["s"], w["act"]
    for item, v in (("ln(F_S-AM/F_S-RCK)", x), ("ln(C_S-AM/C_S-RCK)", x)):
        for sc, m in (("D_M", np.ones(len(x), bool)), ("active", act)):
            assert c[(item, sc, "sd")] == pytest.approx(np.std(v[m]), abs=1e-12)
            assert c[(item, sc, "share_abs_gt_1pct")] == pytest.approx(np.mean(np.abs(v[m]) > 0.01), abs=1e-12)
            assert c[(item, sc, "q50")] == pytest.approx(np.median(v[m]), abs=1e-12)
    pi = np.clip(w["inp"]["frames"]["S-RCK"]["pi"].to_numpy() + 0.01 * act, 0, 1) - w["inp"]["frames"]["S-RCK"]["pi"].to_numpy()
    assert c[("pi_S-AM - pi_S-RCK", "active", "mean")] == pytest.approx(pi[act].mean(), abs=1e-12)
    assert abs(c[("split_lnF", "D_M", "share_sum_gap")]) < 1e-9 and c[("trunc22", "D_M", "n_dates")] == 34.0


def test_dx_lvl_is_monthly_diagnostic(world):
    inp = world["inp"]
    assert np.allclose(inp["F"]["DX-LVL"], W.lvl(inp["d"], inp["F"]["S-AM"], inp["F"]["S-RCK"]), rtol=1e-12, atol=0)
    g = np.log(inp["F"]["DX-LVL"] / inp["F"]["S-RCK"])                  # постоянно в месяце
    assert pd.Series(g).groupby(inp["d"].to_period("M").astype(str).to_numpy()).std(ddof=0).max() < 1e-12
    assert abs(inp["F"]["DX-LVL"][0] / inp["F"]["S-RCK"][0] - 1) < 1e-12       # до активных дней сдвиг 0


def test_params_known_answer(world):     # доля месяцев с θ ≠ 0: lam = 0 в месяцах кратных 3, иначе 0,1
    inp, dg = world["inp"], dict(world["t"]["params"].query("kind == 'months' and item == 'share_theta_nonzero'")[["variant", "value"]].values)
    mon = pd.Series(inp["d"][inp["d"] >= W.ACT].to_period("M").to_timestamp()).drop_duplicates()
    for v in ("S-AM", "S-AMT", "S-AMX", "S-AMP"):
        assert dg[v] == pytest.approx(float((mon.dt.month % 3 != 0).mean()), abs=1e-12)
    assert set(world["t"]["sel"]["variant"]) == {"S-AM", "S-AMT", "S-AMX", "S-AMP"}


def test_write_check_and_key_contents(world, tmp_path, monkeypatch):
    W.activate(world, monkeypatch)
    cp = tmp_path / "CHECKPOINT.json"
    cp.write_text(world["cp"].read_text(encoding="utf-8"), encoding="utf-8")
    rep = tmp_path / "rep"
    rep.mkdir()
    t = E.write(rep, cp, world["amdir"], world["rck"], world["rcd"], world["feat"])
    assert sorted(p.name for p in rep.iterdir()) == sorted(E.OUTS)
    assert all((rep / n).read_text(encoding="utf-8").startswith(MARK) for n in E.OUTS)          # первая строка отчёта — пометка (разд. 6.5)
    k = json.loads(cp.read_text(encoding="utf-8"))[C.KEY]
    assert (k["n_holm"], k["n_holm_wide"], k["m_family"], k["boot"], k["boot_block"], k["boot_seed"], k["lag_main"], k["ktrim"]) == (877, 3459, 10, 10000, 20, 0, 8, 22)
    assert (k["decision"], k["answer"], k["h_am1"], k["lvl"]) == ("AM-DEC-1", "да", True, True)
    assert {n: hashlib.sha256((rep / n).read_bytes()).hexdigest() for n in E.OUTS} == k["outputs"]
    assert t["dec"].set_index("id").at["AM-DEC", "value"] == "AM-DEC-1"
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [cp, *rep.iterdir()]}
    assert E.check(rep, cp, world["amdir"], world["rck"], world["rcd"], world["feat"]) == []
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [cp, *rep.iterdir()]} == sha        # --check только читает
