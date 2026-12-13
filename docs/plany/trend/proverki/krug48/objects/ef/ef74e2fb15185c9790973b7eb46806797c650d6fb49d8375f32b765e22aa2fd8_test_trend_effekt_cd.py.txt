"""Тесты Л5 (effekt_cd): известный ответ разложения, мутации, классификация сделок, контроль сдвигом, --check."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/trend"))
import effekt_cd as E  # noqa: E402
import effekt_cd_lib as L  # noqa: E402
import effekt_cd_sdelki as SD  # noqa: E402

IDX = pd.bdate_range("2022-01-03", periods=300)
KR = pd.Series(10.0, index=IDX)


def frames(pa: np.ndarray, px: np.ndarray, ret: np.ndarray, pd_=None) -> dict:
    """A, C, D на синтетике: ret — логдоходность бумаги; gross = pos·ret."""
    ix = IDX[:len(pa)]
    mk = lambda p: dict(pos=pd.DataFrame(p, index=ix), ret=pd.DataFrame(p * ret, index=ix))  # noqa: E731
    return {"A": mk(pa), "C": mk(px), "D": mk(px if pd_ is None else pd_)}


def test_decomposition_sum_equals_difference_known_answer():
    assert E.synthetic_residual() < 1e-12


def test_mutation_interest_term_dropped_is_caught():
    assert E.synthetic_residual(term_fdr=False) > 1e-4


def _synthetic_pair():
    rng = np.random.default_rng(7)
    ret = pd.DataFrame(rng.normal(0.0004, 0.01, (300, 4)), index=IDX)
    pa = pd.DataFrame(rng.choice([-1.0, 0.0, 1.0], (300, 4), p=[.2, .4, .4]), index=IDX)
    px = pa.where(rng.random((300, 4)) > .5, 0.0)
    return L.portfolio(ret * pa.abs(), pa, KR), L.portfolio(ret * px.abs(), px, KR)


@pytest.mark.parametrize("order", L.ORDERS)
def test_identity_holds_for_every_order(order):
    PA, PX = _synthetic_pair()
    t = L.decompose(PA, PX, order=order)
    assert abs(t["residual"]) < 1e-12
    assert abs(t["dS"] - (t["T_trade"] + t["T_comm"] + t["T_fdr"] + t["T_vol"])) < 1e-12


@pytest.mark.parametrize("order", L.ORDERS)
def test_mutation_interest_dropped_caught_in_every_order(order):
    PA, PX = _synthetic_pair()
    assert abs(L.decompose(PA, PX, term_fdr=False, order=order)["residual"]) > 1e-4


def test_orders_give_different_shares_but_same_total_and_unknown_order_refused():
    PA, PX = _synthetic_pair()
    s, v, n = (L.decompose(PA, PX, order=o) for o in L.ORDERS)   # sym, vol_first, num_first
    assert v["dS"] == pytest.approx(n["dS"]) and s["dS"] == pytest.approx(n["dS"])
    assert not (v["T_vol"] == pytest.approx(n["T_vol"]))
    assert min(v["T_vol"], n["T_vol"]) <= s["T_vol"] <= max(v["T_vol"], n["T_vol"])  # симметричный — между крайними
    with pytest.raises(ValueError):
        L.decompose(PA, PX, order="other")


def test_order_ranges_known_answer_and_mutation_single_order_is_a_point():
    import effekt_cd_orders as OR
    PA, PX = _synthetic_pair()
    P = {"A": PA, "C": PX, "D": PX}
    od, rg = OR.order_tables("S3", P)
    assert (od.residual.abs() < 1e-12).all() and len(od) == 6
    v = rg[rg.channel.str.contains("волатильности") & (rg.approach == "C")].iloc[0]
    shares = od[od.approach == "C"].share_vol * 100
    assert v.share_min_pct == pytest.approx(shares.min()) and v.share_max_pct == pytest.approx(shares.max())
    assert v.share_max_pct > v.share_min_pct          # диапазон, а не точка
    sums = od.groupby(["approach", "order"])[["share_cut_trades", "share_fdr", "share_vol"]].sum().sum(axis=1)
    assert (sums - 1).abs().max() < 1e-12             # доли каждого порядка в сумме 1


def test_two_trading_sharpes_differ_and_are_named_apart():
    PA, _ = _synthetic_pair()
    assert L.sharpe_stage5c_gross(PA) != pytest.approx(L.sharpe_after_comm(PA))   # до и после комиссии — разные числа
    assert not hasattr(L, "sharpe_trading")                                       # старое двусмысленное имя убрано


def test_zero_rate_gives_zero_interest_term_and_split_is_exact():
    rng = np.random.default_rng(3)
    ret = rng.normal(0.0005, 0.01, (300, 5))
    pa = rng.choice([-1.0, 1.0], (300, 5))
    px = np.where(rng.random((300, 5)) > .4, pa, 0.0)
    fr = frames(pa, px, ret)
    kr0 = pd.Series(0.0, index=IDX)
    PA, PX = L.portfolio(fr["A"]["ret"], fr["A"]["pos"], kr0), L.portfolio(fr["C"]["ret"], fr["C"]["pos"], kr0)
    t = L.decompose(PA, PX)
    assert abs(t["T_fdr"]) < 1e-15 and abs(t["residual"]) < 1e-12
    assert abs(t["dS"] - (t["T_trade"] + t["T_comm"] + t["T_vol"])) < 1e-12


def test_constant_exposure_halving_gives_pure_volatility_term():
    """X = A с вдвое меньшей доходностью и без комиссии/ставки: Шарп тот же, но |ΔN|/σ меняется одинаково — остаток 0."""
    ret = np.tile(np.array([[0.01, -0.004]]), (300, 1)) * (1 + 0.1 * np.sin(np.arange(300)))[:, None]
    pa = np.ones((300, 2))
    fr = frames(pa, pa, ret)
    kr0 = pd.Series(0.0, index=IDX)
    PA = L.portfolio(fr["A"]["ret"], fr["A"]["pos"], kr0)
    PX = dict(PA, gross=PA["gross"] * 0.5, comm=PA["comm"] * 0.5, total=PA["total"] * 0.5, excess=PA["excess"] * 0.5)
    t = L.decompose(PA, PX)
    assert abs(t["dS"]) < 1e-12 and abs(t["residual"]) < 1e-12


def test_shortened_trade_is_not_counted_as_cut():
    n = 300
    ret = np.full((n, 1), 0.001)
    pa = np.zeros((n, 1)); pa[10:20] = 1.0                     # одна сделка A, 10 дней
    px = np.zeros((n, 1)); px[10:14] = 1.0                     # C держит 4 из 10 дней
    pc = np.zeros((n, 1)); pc[10:20] = 1.0                     # D держит всё
    fr = frames(pa, px, ret, pd_=pc)
    tr = SD.trade_table(fr, "C", "S3")
    assert list(tr.group) == ["укорочена"] and tr.days_on.iloc[0] == 4
    assert SD.trade_table(fr, "D", "S3").group.iloc[0] == "сохранена"
    mut = SD.trade_table(fr, "C", "S3", mut_short_as_full=True)
    assert mut.group.iloc[0] == "отсечена целиком" != tr.group.iloc[0]       # мутация меняет класс
    pz = np.zeros((n, 1))
    assert SD.trade_table(frames(pa, pz, ret), "C", "S3").group.iloc[0] == "отсечена целиком"


def test_trade_result_includes_entry_and_exit_commission():
    n = 60
    ret = np.full((n, 1), 0.01)
    pa = np.zeros((n, 1)); pa[5:15] = 1.0
    tr = SD.trade_table(frames(pa, pa, ret), "C", "S3")
    assert tr.result.iloc[0] == pytest.approx(10 * 0.01 - 2 * L.COMM)


def test_flip_is_two_trades_with_one_commission_each_side():
    n = 40
    ret = np.full((n, 1), 0.01)
    pa = np.zeros((n, 1)); pa[5:10] = 1.0; pa[10:15] = -1.0
    tr = SD.trade_table(frames(pa, pa, ret), "C", "S3")
    assert len(tr) == 2 and tr.result.sum() == pytest.approx(5 * 0.01 - 5 * 0.01 - 4 * L.COMM)


def _control_world(informative: bool):
    rng = np.random.default_rng(11)
    n = 600
    idx = pd.bdate_range("2022-01-03", periods=n)
    r = rng.normal(0, 0.01, (n, 3))
    pa = np.ones((n, 3))
    bad = (r < 0)  # «фильтр, знающий будущее»: отсекает убыточные дни
    px = np.where(bad, 0.0, 1.0) if informative else (rng.random((n, 3)) > .5).astype(float)
    mk = lambda p: dict(pos=pd.DataFrame(p, index=idx), ret=pd.DataFrame(p * r, index=idx))  # noqa: E731
    return {"A": mk(pa), "C": mk(px), "D": mk(px)}, pd.Series(10.0, index=idx)


def test_control_gives_small_p_for_informative_filter_and_large_for_random_mask():
    fr, kr = _control_world(True)
    assert L.random_cut_control(fr, "C", kr, reps=300)["p_sharpe_after_comm"] < 0.02
    fr, kr = _control_world(False)
    assert L.random_cut_control(fr, "C", kr, reps=300)["p_sharpe_after_comm"] > 0.05


def test_mutation_zero_shift_reproduces_filter_and_is_refused():
    fr, kr = _control_world(True)
    rfcd = L.portfolio(fr["A"]["ret"], fr["A"]["pos"], kr)["rfcd"]
    act = L._trade_stats(fr["C"]["ret"].to_numpy(float), fr["C"]["pos"].to_numpy(float), rfcd)
    assert L.masked_stats(fr, "C", 0, rfcd) == pytest.approx(act)            # нулевой сдвиг = сам фильтр
    assert L.masked_stats(fr, "C", 7, rfcd)[1] != pytest.approx(act[1])      # ненулевой — нет
    with pytest.raises(ValueError):
        L.random_cut_control(fr, "C", kr, reps=5, min_shift=0)


def test_control_is_deterministic_with_fixed_seed():
    fr, kr = _control_world(True)
    a, b = L.random_cut_control(fr, "C", kr, reps=50), L.random_cut_control(fr, "C", kr, reps=50)
    assert a == b


def test_real_positions_equal_v4_and_cut_date():
    fr = L.load_frames("S3", ext=True)
    assert fr["A"]["pos"].index.max() <= L.CUT
    v4 = L.ML.load_positions()
    x = v4[(v4.strategy == "S3_Donchian") & (v4.approach == "C") & (v4.date >= "2022-01-01") & (v4.date <= "2025-12-31")]
    w = L.load_frames("S3")["C"]["pos"].stack()
    m = x.set_index(["date", "ticker"])["position"]
    assert (w.reindex(m.index).fillna(0) == m).all()


def test_real_decomposition_identity_and_trading_part_reproduces_print():
    kr = L.ML.load_key_rate()
    for s in L.STRATS:
        fr = L.load_frames(s)
        d, _, _ = E.decomp_tables(s, fr, kr)
        assert d.residual.abs().max() < 1e-10
        r = E.repro_rows(s, fr, kr)
        assert (r.sharpe_stage5c_gross - r.printed_sharpe_trading).abs().max() < 2e-3
        assert (r.sharpe_excess - r.printed_sharpe_excess).abs().max() < 0.015


def _digest():
    h = hashlib.sha256()
    for f in sorted((E.OUT).glob("*.csv")) + [E.DOC]:
        h.update(f.read_bytes())
    return h.hexdigest()


def test_cli_check_ok_writes_nothing_and_unknown_flag_refused():
    before = _digest()
    r = subprocess.run([sys.executable, str(ROOT / "scripts/trend/effekt_cd.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stdout + r.stderr
    assert _digest() == before
    for bad in ("--help", "--chek", ""):
        q = subprocess.run([sys.executable, str(ROOT / "scripts/trend/effekt_cd.py")] + ([bad] if bad else []),
                           capture_output=True, text=True)
        assert q.returncode == 2
    assert _digest() == before


def test_files_not_longer_than_500_lines():
    for f in ("effekt_cd.py", "effekt_cd_lib.py", "effekt_cd_sdelki.py"):
        assert len((ROOT / "scripts/trend" / f).read_text(encoding="utf-8").splitlines()) <= 500
