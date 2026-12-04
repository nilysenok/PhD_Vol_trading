"""Л12 (Т-003): движок честного отбора — окно обучения, мера и планки, общие параметры, критерий, обрезка данных, реестр.

Быстрые тесты на синтетике (ряд цен случайного блуждания); тяжёлое (сверка с a_sprav на реальных данных, --check) — под TREND_SLOW=1.
"""
import os
import sys
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
import chest_k2 as K2  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_run as CR  # noqa: E402
import chest_sel as CS  # noqa: E402
import perezapusk_lib as PL  # noqa: E402

SLOW = os.environ.get("TREND_SLOW") == "1"


def synth(seed=7, start="2014-06-09", end="2026-02-03"):
    """Случайное блуждание, дневные бары: все колонки ohlcv_daily_full для одного тикера."""
    d = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, len(d))))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.003, len(d)))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.006, len(d))))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.006, len(d))))
    return pd.DataFrame({"ticker": "SYN", "date": d, "open": o, "high": h, "low": lo, "close": c, "volume": rng.integers(1000, 5000, len(d)).astype(float)})


@pytest.fixture(scope="module")
def mods():
    return PL.load_modules(CS.code_dir())


def ctx_of(mods, df):
    return CS.Ctx(mods[0], mods[1], df, "SYN")


CFG = CL.Cfg(name="t", comm=0.0040)


# ───────────── окно обучения: известный ответ ─────────────
def test_window_known_answers(mods):
    c = ctx_of(mods, synth())
    yb = lambda y: mods[0]._year_bounds(c.dates, y)[0]  # noqa: E731
    W = mods[0].WARMUP
    assert CS.window(c, 2023, CFG) == (W, yb(2023), yb(2023) - 1)                                # до 1 января Y, бар стыка исключён
    assert CS.window(c, 2023, replace(CFG, bar="zaplata")) == (W, yb(2023), yb(2023))            # как в заплате
    assert CS.window(c, 2023, replace(CFG, window="code", bar="zaplata")) == (W, yb(2024), yb(2024))   # как в коде: до конца года Y
    assert CS.window(c, 2024, replace(CFG, window="lastK", K=2)) == (yb(2022), yb(2024), yb(2024) - 1)
    assert CS.window(c, 2025, replace(CFG, window="lastK", K=5)) == (yb(2020), yb(2025), yb(2025) - 1)
    for Y in (2022, 2025):                                                                       # одни параметры на все годы: окно до 2022
        assert CS.window(c, Y, replace(CFG, window="fixed")) == (W, yb(2022), yb(2022) - 1)


def test_window_never_reaches_year_Y(mods):
    c = ctx_of(mods, synth())
    for Y in (2022, 2023, 2024, 2025):
        for cfg in (CFG, replace(CFG, window="lastK", K=3), replace(CFG, window="fixed")):
            _, te, me = CS.window(c, Y, cfg)
            assert c.dates[me - 1] < pd.Timestamp(f"{Y}-01-01") and me <= te <= mods[0]._year_bounds(c.dates, Y)[0]


# ───────────── мутация: окно захватывает год Y ─────────────
def _corrupt(df, mask, seed=3):
    df = df.copy()
    f = np.exp(np.random.default_rng(seed).normal(0, 0.15, int(mask.sum())))
    for col in ("open", "high", "low", "close"):
        df.loc[mask, col] = df.loc[mask, col].to_numpy() * f
    return df


def _top(mods, df, cfg, Y=2023):
    c = ctx_of(mods, df)
    rec = CS.select(c, "S3", cfg, *CS.window(c, Y, cfg))
    return [(sorted(sp.items()), str(sorted(rm.items())), sorted(ep.items()), k) for sp, rm, ep, k in rec["top10"]]


def test_corrupting_year_Y_changes_nothing_when_window_ends_before_Y(mods):
    df = synth()
    bad = _corrupt(df, (df["date"] >= "2023-01-02").to_numpy())                    # порча цен с ВТОРОГО бара года Y и дальше
    assert _top(mods, df, CFG) == _top(mods, bad, CFG)


def test_mutation_window_covering_year_Y_is_caught(mods):
    """Подложенная ошибка: окно «как в коде» (до конца года Y) — порча цен года Y обязана менять выбор; тест выше на такой код упал бы."""
    df = synth()
    bad = _corrupt(df, ((df["date"] >= "2023-01-02") & (df["date"] < "2024-01-01")).to_numpy())
    leak = replace(CFG, window="code", bar="zaplata")
    assert _top(mods, df, leak) != _top(mods, bad, leak)


def test_boundary_bar_excluded_only_in_excl_mode(mods):
    """Порча только первого бара года Y: в режиме «исключён» критерий не меняется; в режиме «как в заплате» — меняется (доходность последнего бара обучения)."""
    df = synth()
    first = df.index[df["date"] >= "2023-01-01"][0]
    bad = _corrupt(df, (df.index == first))
    c0, c1 = ctx_of(mods, df), ctx_of(mods, bad)
    pos = np.ones(c0.n)                                                              # длинная позиция на весь ряд: последний бар обучения в позиции

    def crit(c, cfg):
        s, te, me = CS.window(c, 2023, cfg)
        return CS.score_fn(c, cfg, CS.make_mask(c.n, s, me))(pos)[0]
    assert crit(c0, CFG) == crit(c1, CFG)
    z = replace(CFG, bar="zaplata")
    assert crit(c0, z) != crit(c1, z)
    assert _top(mods, df, CFG) == _top(mods, bad, CFG)


# ───────────── мера, отклонения, планки ─────────────
def test_mera_known_answers():
    t = CL.targets()
    assert len(t) == 12 and CL.mera(CL.deviations(dict(t))) == 0.0
    for k in t:                                                                     # каждое из 12 чисел входит в меру
        v = dict(t)
        v[k] = t[k] * 1.3
        assert CL.mera(CL.deviations(v)) == pytest.approx(30.0), k


def test_deviation_divides_by_target_not_by_value():
    v = dict(CL.targets())
    v[("S3", "ret")] = 2 * CL.PRINTED["S3"]["ret"]
    assert CL.deviations(v)[("S3", "ret")] == pytest.approx(100.0)                   # делением на значение вышло бы 50
    v = dict(CL.targets())
    v[("S3", "dd")] = -17.45                                                         # цель −34,9: знак цели не ломает отклонение
    assert CL.deviations(v)[("S3", "dd")] == pytest.approx(50.0)
    v[("S4", "sharpe")] = -0.175
    assert CL.deviations(v)[("S4", "sharpe")] == pytest.approx((-0.175 - 0.92) / 0.92 * 100)


def test_mera_requires_all_twelve():
    with pytest.raises(ValueError):
        CL.mera({k: 1.0 for k in list(CL.targets())[:11]})


def test_planka_boundaries():
    assert [CL.planka(x) for x in (0, 5.0, 5.0001, 10.0, 10.0001, 20.0, 20.0001, 146.1)] == [5, 5, 10, 10, 20, 20, 0, 0]


def test_best_prefers_fewer_free_decisions_on_tie():
    base = {c: 1.0 for c in CL.REESTR_COLS}
    rows = [dict(base, name="R-040", num=1, mera_pct=50.0), dict(base, name="LIT", num=17, mera_pct=50.0), dict(base, name="OB-040", num=11, mera_pct=60.0),
            dict(base, name="R-040-zap", num=1, mera_pct=10.0)]
    assert CL.best(pd.DataFrame(rows))["name"] == "LIT"                              # строки «-zap» не участвуют; при равенстве — проще (0 решений)


# ───────────── общие параметры на 17 бумаг ─────────────
def _pools(sets, tickers):
    return {t: {("S3", 2022): {"pool": [(sp, rm, ep, 0.0) for sp, rm, ep in sets[:2]]}} for t in tickers}


def _sets():
    return [({"dc_window": w}, {"initial_sl_mult": 2.0}, {"consec_entry": 1}) for w in (10, 15, 20, 25)]


def test_common_rank_is_not_chosen_by_one_ticker():
    s, tk = _sets(), ["A", "B", "C"]
    pools = _pools(s, tk)
    pools["A"][("S3", 2022)]["pool"] = [(*x, 0.0) for x in s]
    # Шарп (наборы × бумаги): набор 0 — лучший у A (5), у B и C худший; набор 1 — второй у всех
    sh = {0: (5.0, -1.0, -1.0), 1: (1.0, 0.5, 0.5), 2: (0.0, 0.2, 0.1), 3: (-1.0, 0.0, 0.0)}
    ev = {t: {("S3", 2022): [(sh[i][j], np.array([1.0, -1.0])) for i in range(4)]} for j, t in enumerate(tk)}
    cfg = replace(CFG, common="rank")
    out = CR.choose_common(cfg, pools, ev, tk)[("S3", 2022)]
    assert out[0][0] == {"dc_window": 15}                                            # лучший средний ранг; выбор по одной бумаге дал бы dc_window 10
    assert out[0][3] == pytest.approx((2 + 1 + 1) / 3)


def test_common_ust_share_of_profitable_pairs_then_sharpe():
    s, tk = _sets(), ["A", "B"]
    pools = _pools(s, tk)
    pools["A"][("S3", 2022)]["pool"] = [(*x, 0.0) for x in s]
    win = np.array([1.0, 1.0, 1.0])                                                  # три года: все прибыльные
    mix = np.array([1.0, -1.0, -1.0])
    ev = {"A": {("S3", 2022): [(0.1, mix), (0.0, win), (0.3, win), (0.2, mix)]}, "B": {("S3", 2022): [(0.1, mix), (0.0, win), (0.5, win), (0.2, mix)]}}
    out = CR.choose_common(replace(CFG, common="ust", criterion="ust"), pools, ev, tk)[("S3", 2022)]
    assert [o[0]["dc_window"] for o in out[:2]] == [20, 15]                          # доля пар 1,0 у обоих; при равенстве — средний Шарп (0,4 > 0)
    assert out[0][3] == 1.0


# ───────────── критерий «доля прибыльных лет», ансамбль, LIT ─────────────
def test_year_sums_known_answer_and_sign_mutation(mods):
    c = ctx_of(mods, synth())
    pos = np.zeros(c.n)
    mask = np.zeros(c.n, dtype=bool)
    i0, i1 = mods[0]._year_bounds(c.dates, 2020)[0], mods[0]._year_bounds(c.dates, 2023)[0]
    mask[i0:i1] = True
    pos[i0:i1] = 1.0
    ys = CS.year_sums(c, pos, mask, 0.0)
    assert len(ys) == 3 and ys[0] == pytest.approx(c.lr[i0:mods[0]._year_bounds(c.dates, 2021)[0]].sum())
    flipped = CS.year_sums(c, -pos, mask, 0.0)
    assert np.allclose(flipped, -ys)                                                  # перепутанный знак меняет долю прибыльных лет


def test_ensemble_kinds_known_answers(mods):
    c = ctx_of(mods, synth())
    a = ({"dc_window": 20}, mods[1].TREND_RM_GRID_V4[0], mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0], 0.0)
    b = ({"dc_window": 10}, mods[1].TREND_RM_GRID_V4[5], mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0], 0.0)
    end = mods[0]._year_bounds(c.dates, 2024)[0]
    pa = CS.positions(c, "S3", [a], ["single"], end)["single"]
    pb = CS.positions(c, "S3", [b], ["single"], end)["single"]
    assert not np.array_equal(pa, pb)
    out = CS.positions(c, "S3", [a] * 5 + [b] * 5, ["mean5", "mean10", "vote10"], end)
    assert np.array_equal(out["mean5"], pa)                                           # среднее 5 — первые пять наборов
    assert np.allclose(out["mean10"], (pa + pb) / 2)
    same = CS.positions(c, "S3", [a] * 10, ["vote10", "mean10"], end)
    assert np.array_equal(same["vote10"], pa) and np.array_equal(same["mean10"], pa)


def test_lit_sets_known_values(mods):
    c = ctx_of(mods, synth())
    s3, s4 = CS.lit_sets(c, "S3")[0], CS.lit_sets(c, "S4")[0]
    assert s3[0] == {"dc_window": 20} and s4[0] == {"atr_period": 10, "multiplier": 3.0}
    assert s3[1] == mods[1].TREND_RM_GRID_V4[0] and s3[2] == {"consec_entry": 1, "cooldown_bars": 0, "min_hold": 0, "min_strength": 0.0}


def test_narrow_grid_values_are_in_code_grid(mods):
    for sid, g in CS.NARROW.items():
        for k, vals in g.items():
            assert set(vals) <= set(mods[0].SIGNAL_GRIDS[sid][k])


def test_krug1_matches_card():
    cs = CL.krug1()
    assert [c.num for c in cs] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
    by = {c.name: c for c in cs}
    assert by["O5-005"].K == 5 and by["O5-005"].comm == 0.0005 and by["F21-040"].window == "fixed" and by["OB-040"].common == "rank"
    assert by["U5-040"].ensemble == "mean5" and by["U10-005"].ensemble == "mean10" and by["UZ-040"].sig == "narrow"
    assert by["UST-040"].criterion == "ust" and not by["UST-040"].main_filter and by["UST-OB-005"].common == "ust" and not by["BF-005"].main_filter
    assert all(c.bar == "excl" for c in cs) and all(c.bar == "zaplata" for c in CL.zaplata())


# ───────────── данные после 27.02.2026 до счёта не доходят ─────────────
def test_rows_after_cutoff_never_reach_compute(tmp_path, monkeypatch):
    import a_sprav_lib as AS
    df = synth(end="2026-03-06")
    assert df["date"].max() > pd.Timestamp("2026-02-27")
    df.to_parquet(tmp_path / "ohlcv_daily_full.parquet")
    monkeypatch.setattr(AS, "DATA", tmp_path)
    assert AS.load_daily()["date"].max() <= pd.Timestamp("2026-02-27")
    pos = pd.DataFrame({"date": pd.to_datetime(["2025-12-30", "2026-03-02"]), "strategy": "S3_Donchian", "tf": "daily", "ticker": "SYN", "approach": "A",
                        "test_year": [2025, 2026], "position": 1.0, "daily_gross_return": 0.0})
    pos.to_parquet(tmp_path / "p.parquet")
    assert CL.read_pos(tmp_path / "p.parquet")["date"].max() <= pd.Timestamp("2025-12-31")


def test_reestr_is_append_only(tmp_path):
    p = tmp_path / "reestr.csv"
    row = {c: 1.0 for c in CL.REESTR_COLS}
    row.update(name="X", num=1, config="c", note="")
    CL.append_reestr(row, p)
    with pytest.raises(SystemExit):
        CL.append_reestr(row, p)
    CL.append_reestr(dict(row, name="Y", num=2), p)
    assert list(CL.read_reestr(p)["name"]) == ["X", "Y"]


def test_pool_limited_to_two_processes():
    with pytest.raises(SystemExit):
        CR.make_pool(3)


# ───────────── круг 2 (Л13): карточка, критерии общих параметров, без отбора, DSR, честная половина ─────────────
def test_krug2_matches_card_and_krug1_text_unchanged():
    cs = CL.krug2()
    assert [c.num for c in cs] == list(range(25, 37)) and len({c.name for c in cs}) == 12
    by = {c.name: c for c in cs}
    assert [by[n].K for n in ("OB2-040", "OB3-040", "OB5-040")] == [2, 3, 5] and by["OBF21-040"].window == "fixed"
    assert by["OBU10-040"].ensemble == "mean10" and by["OB30-040"].ensemble == "vote30"
    assert by["OBP-040"].common == "port" and by["OBP-040"].comm == 0.0040 and by["OBP-005"].comm == 0.0005
    assert by["OBD-040"].common == "rank_ret" and by["OBK-040"].common == "rank_rr"
    assert by["VSE-SR"].vse and by["VSE-SR"].ensemble == "gridmean" and by["VSE-GOL"].ensemble == "gridvote"
    assert all(c.bar == "excl" for c in cs) and all(c.common for c in cs if not c.vse)
    assert len(CL.all_cfgs()) == 24 + 12 + 2
    # описание варианта круга 1 не изменилось (его читают манифесты и --check)
    assert CL.all_cfgs()["OB-040"].describe() == ("окно: с начала данных до 1 января Y; комиссия отбора 0.40 %; бар на стыке: исключён; критерий: Шарп после комиссии; "
                                                   "основной фильтр вкл; ансамбль: голосование 10; общие параметры на 17 бумаг: средний ранг")
    assert len({by[n].sel_key() for n in ("OBU10-040", "OB30-040", "OBP-040", "OBD-040", "OBK-040")}) == 1 != len({by["OB2-040"].sel_key(), by["OBP-040"].sel_key()})


def _sets3():
    return [({"dc_window": w}, {"initial_sl_mult": 2.0}, {"consec_entry": 1}) for w in (10, 15, 20)]


def _pools3(tk):
    return {t: {("S3", 2022): {"pool": [(*x, 0.0) for x in _sets3()]}} for t in tk}


def _ev4(nets, dd=-0.1):
    """Критерии (Шарп, суммы net по годам, просадка, ряд net) из рядов net по наборам."""
    return [(float(np.mean(n) / np.std(n, ddof=1)) if np.std(n) > 0 else 0.0, np.array([np.sum(n)]), dd, np.array(n, float)) for n in nets]


def _dates(n, start=0):
    return np.arange(start, start + n, dtype="int64")


def test_port_criterion_known_answer_and_single_ticker_mutation():
    tk = ["A", "B", "C"]
    up = [0.01, -0.004, 0.02, 0.0]                                                    # Шарп хуже, чем у набора 0 на бумаге A
    nets = {"A": [[0.02, 0.01, 0.03, 0.02], up, [0.0] * 4], "B": [[-0.02, -0.01, -0.03, -0.02], up, [0.0] * 4], "C": [[-0.02, -0.01, -0.03, -0.02], up, [0.0] * 4]}
    ev = {t: {("S3", 2022): _ev4(nets[t])} for t in tk}
    dt = {t: {("S3", 2022): _dates(4)} for t in tk}
    cfg = replace(CFG, common="port")
    out = CR.choose_common(cfg, _pools3(tk), ev, tk, dt)[("S3", 2022)]
    assert out[0][0] == {"dc_window": 15}                                             # лучший для портфеля; по бумаге A лучший — набор 0
    assert out[0][3] == pytest.approx(np.mean(up) / np.std(up, ddof=1) * np.sqrt(252))   # Шарп портфеля: масштаб 1/3 на Шарп не влияет
    assert out[-1][0] == {"dc_window": 10}                                            # портфель набора 0 — отрицательный
    mut = CR.choose_common(cfg, _pools3(["A"]), {"A": ev["A"]}, ["A"], {"A": dt["A"]})[("S3", 2022)]   # мутация: критерий считает одну бумагу
    assert mut[0][0] == {"dc_window": 10} and mut[0][0] != out[0][0]


def test_port_criterion_missing_day_is_zero_and_divides_by_all_tickers():
    a, b = [0.01, -0.02, 0.03, 0.0], [0.02, 0.01, -0.01]                              # у B нет первого дня
    ev = {"A": {("S3", 2022): _ev4([a, a, a])}, "B": {("S3", 2022): _ev4([b, b, b])}}
    dt = {"A": {("S3", 2022): _dates(4)}, "B": {("S3", 2022): _dates(3, 1)}}
    s = CR.port_sharpe(ev, dt, ["A", "B"], ("S3", 2022), 3)
    p = (np.array(a) + np.r_[0.0, b]) / 2
    assert s[0] == pytest.approx(p.mean() * np.sqrt(252) / p.std(ddof=1))
    ev["B"][("S3", 2022)] = None                                                      # у B нет окна: делим на 2 всё равно (ряд A/2, масштаб Шарпа не меняет)
    s2 = CR.port_sharpe(ev, dt, ["A", "B"], ("S3", 2022), 3)
    assert s2[0] == pytest.approx(np.mean(a) * np.sqrt(252) / np.std(a, ddof=1))


def test_rank_return_and_rank_ratio_known_answers():
    tk = ["A", "B"]
    ret = {"A": (3.0, 2.0, 1.0), "B": (-1.0, 2.0, 1.0)}
    dd = {"A": (-0.5, -0.5, -0.01), "B": (-0.5, -0.5, -0.01)}
    sh = {"A": (9.0, 1.0, 0.5), "B": (9.0, 1.0, 0.5)}                                 # по Шарпу лучший у обеих бумаг — набор 0
    ev = {t: {("S3", 2022): [(sh[t][i], np.array([ret[t][i]]), dd[t][i]) for i in range(3)]} for t in tk}
    by_sharpe = CR.choose_common(replace(CFG, common="rank"), _pools3(tk), ev, tk)[("S3", 2022)]
    by_ret = CR.choose_common(replace(CFG, common="rank_ret"), _pools3(tk), ev, tk)[("S3", 2022)]
    by_rr = CR.choose_common(replace(CFG, common="rank_rr"), _pools3(tk), ev, tk)[("S3", 2022)]
    assert by_sharpe[0][0] == {"dc_window": 10}
    assert by_ret[0][0] == {"dc_window": 15} and by_ret[0][3] == pytest.approx(1.5)                   # ранги по доходности: набор 1 — второй у A (2) и первый у B (1)
    assert by_rr[0][0] == {"dc_window": 20} and by_rr[0][3] == pytest.approx(1.0)                     # доходность/просадка: у набора 2 лучшее отношение в обеих
    flat = {t: {("S3", 2022): [(1.0, np.array([1.0]), 0.0)] * 3} for t in tk}                          # нулевая просадка: ни inf, ни nan
    assert np.isfinite(CR.choose_common(replace(CFG, common="rank_rr"), _pools3(tk), flat, tk)[("S3", 2022)][0][3])


def test_common_pick_count_vote30_vs_vote10():
    sets = [({"dc_window": w}, {"initial_sl_mult": 2.0}, {"consec_entry": 1}) for w in range(10, 50)]
    pools = {"A": {("S3", 2022): {"pool": [(*x, 0.0) for x in sets]}}}
    ev = {"A": {("S3", 2022): [(float(i), np.array([1.0]), -0.1) for i in range(40)]}}
    r10 = CR.choose_common(replace(CFG, common="rank"), pools, ev, ["A"])[("S3", 2022)]
    r30 = CR.choose_common(replace(CFG, common="rank", ensemble="vote30"), pools, ev, ["A"])[("S3", 2022)]
    assert len(r10) == 10 and len(r30) == 30 and r30[:10] == r10 and r30[0][0] == {"dc_window": 49}


def test_combine_known_answers():
    s = np.zeros((30, 3))
    s[:16, 0] = 1.0                                                                   # 16 из 30 — больше половины
    s[:10, 1] = 1.0                                                                   # только первые 10 из 30
    s[:, 2] = np.r_[np.ones(20), -np.ones(10)]
    assert list(CS.combine(s, "vote30")) == [1.0, 0.0, 1.0] and list(CS.combine(s, "vote10")) == [1.0, 1.0, 1.0]
    assert list(CS.combine(s, "gridvote")) == [1.0, 0.0, 1.0]
    assert np.allclose(CS.combine(s, "gridmean"), s.mean(axis=0)) and np.allclose(CS.combine(s, "mean10"), s[:10].mean(axis=0))
    assert np.array_equal(CS.combine(s, "mean5"), s[:5].mean(axis=0)) and np.array_equal(CS.combine(s, "single"), s[0])


def test_grid_backtest_is_causal(mods):
    c = ctx_of(mods, synth())
    e = mods[0]._year_bounds(c.dates, 2023)[1]
    for sid in ("S3", "S4"):
        for sp in mods[0].expand_grid(mods[0].SIGNAL_GRIDS[sid])[:2]:
            for rm in mods[1].TREND_RM_GRID_V4[::90]:
                assert np.array_equal(c.bt(sid, sp, rm, e)[:e], c.bt(sid, sp, rm, c.n)[:e])    # позиции до e не зависят от конца прогона


def _grid_stack(c, mods, sid):
    ep0 = mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0]
    crm = CS.coarse_rm_of(mods[1])
    return np.array([c.exec_(sid, sp, c.bt(sid, sp, rm, c.n), ep0) for sp in mods[0].expand_grid(mods[0].SIGNAL_GRIDS[sid]) for rm in crm])


def test_no_selection_grid_known_answer_and_independent_of_training(mods):
    c = ctx_of(mods, synth())
    stack = _grid_stack(c, mods, "S3")
    assert stack.shape[0] == 4 * len(CS.coarse_rm_of(mods[1])) and len(CS.coarse_rm_of(mods[1])) == 118
    g = CS.grid_positions(c, "S3", ["gridmean", "gridvote"])
    assert np.allclose(g["gridmean"], stack.mean(axis=0)) and set(np.unique(g["gridvote"])) <= {-1.0, 0.0, 1.0}
    assert np.array_equal(g["gridvote"], np.where(np.mean(np.abs(stack), axis=0) > 0.5, 1.0, 0.0) * np.sign(stack.sum(axis=0)))
    assert 0 < np.abs(g["gridmean"]).max() <= 1.0 and not np.allclose(g["gridmean"], 0.0)
    base = CL.Cfg(name="v", comm=0.0, vse=True, ensemble="gridmean")
    ref = CS.stage1(c, base, ["gridmean"])[1]["gridmean"]
    for alt in (replace(base, comm=0.004), replace(base, window="lastK", K=2), replace(base, window="fixed"), replace(base, bar="zaplata")):
        got = CS.stage1(c, alt, ["gridmean"])[1]["gridmean"]
        assert all(np.array_equal(got[s][y], ref[s][y]) for s in ref for y in ref[s])             # окно, комиссия обучения, бар стыка на «без отбора» не влияют
    # мутация «без отбора использует обучение»: среднее только по наборам с положительным Шарпом на обучении до 2022 — другая позиция
    mask = CS.make_mask(c.n, mods[0].WARMUP, mods[0]._year_bounds(c.dates, 2022)[0] - 1)
    keep = np.array([mods[1].calc_sharpe_v4(p, c.lr, mask, np.sqrt(252), 0.004) > 0 for p in stack])
    assert 0 < keep.sum() < len(keep) and not np.allclose(stack[keep].mean(axis=0), g["gridmean"])


def test_positions_vote30_uses_thirty_sets(mods):
    c = ctx_of(mods, synth())
    ep = mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0]
    a = ({"dc_window": 20}, mods[1].TREND_RM_GRID_V4[0], ep, 0.0)
    b = ({"dc_window": 10}, mods[1].TREND_RM_GRID_V4[5], ep, 0.0)
    end = mods[0]._year_bounds(c.dates, 2024)[0]
    sets = [a] * 10 + [b] * 20
    out = CS.positions(c, "S3", sets, ["vote30", "vote10"], end)
    pa, pb = (CS.positions(c, "S3", [x], ["single"], end)["single"] for x in (a, b))
    assert np.array_equal(out["vote10"], pa) and np.array_equal(out["vote30"], CS.combine(np.array([pa] * 10 + [pb] * 20), "vote30"))
    assert not np.array_equal(out["vote10"], out["vote30"])


def test_moments_known_answer():
    sk, ku = K2.moments([0, 0, 0, 4])
    assert sk == pytest.approx(6 / 3 ** 1.5) and ku == pytest.approx(21 / 9)
    assert K2.moments([1, -1, 1, -1]) == pytest.approx((0.0, 1.0))


def test_dsr_known_answers_and_mutations():
    nd = NormalDist()
    trials = np.array([0.0, 0.2, -0.1, 0.4])
    d0, sr0 = K2.dsr(1.0, [1.0, 1.0, 1.0], 253, 0.0, 3.0)                              # нулевая дисперсия испытаний: SR0 = 0
    s = 1 / np.sqrt(252)
    assert sr0 == 0.0 and d0 == pytest.approx(nd.cdf(s * np.sqrt(252) / np.sqrt(1 + s * s / 2)))
    d, sr0 = K2.dsr(0.5, trials, 1000, 0.0, 3.0, n_trials=36)
    g, v = K2.EULER, np.var(trials, ddof=1) / 252
    assert sr0 / np.sqrt(252) == pytest.approx(np.sqrt(v) * ((1 - g) * nd.inv_cdf(1 - 1 / 36) + g * nd.inv_cdf(1 - 1 / (36 * np.e))))
    assert K2.dsr(sr0, trials, 1000, 0.0, 3.0, n_trials=36)[0] == pytest.approx(0.5)  # Шарп равен порогу SR0 — вероятность 0,5
    assert K2.dsr(0.5, trials, 1000, 0.0, 3.0, n_trials=2)[0] > d                      # N не учтён (меньше испытаний) — DSR завышается
    assert K2.dsr(0.5, trials * 2, 1000, 0.0, 3.0, n_trials=36)[0] < d                 # больше разброс испытаний — ниже
    assert K2.dsr(0.5, trials, 4000, 0.0, 3.0, n_trials=36)[0] > d                     # больше наблюдений — выше
    assert K2.dsr(1.5, trials, 1000, -1.0, 3.0, n_trials=36)[0] < K2.dsr(1.5, trials, 1000, 0.0, 3.0, n_trials=36)[0]   # отрицательная асимметрия — ниже
    with pytest.raises(ValueError):
        K2.dsr(0.5, trials, 1000, 0.0, 3.0, n_trials=1)


def test_honest_half_known_answer_and_same_period_mutation():
    a = {"x": 10.0, "y": 20.0, "z": 30.0}
    b = {"x": 50.0, "y": 15.0, "z": 40.0}
    free = {"x": 68, "y": 4, "z": 0}
    assert K2.honest_half(a, b, free) == ("x", 10.0, 50.0, 3)                          # выбран по a, оценён на b: третий из трёх
    assert K2.honest_half(b, a, free) == ("y", 15.0, 20.0, 2)                          # наоборот
    same = K2.honest_half(a, a, free)                                                  # мутация: выбор и оценка на одном подпериоде — мера 10, место 1
    assert same[2] == 10.0 and same[3] == 1 and same != K2.honest_half(a, b, free)
    assert K2.honest_half({"p": 5.0, "q": 5.0}, {"p": 1.0, "q": 2.0}, {"p": 68, "q": 4})[0] == "q"   # равенство меры — меньше свободных решений


# ───────────── тяжёлое: реальные данные ─────────────
@pytest.mark.skipif(not SLOW, reason="TREND_SLOW=1")
def test_engine_equals_a_sprav_on_real_data():
    import chest as C
    t = ["SBER", "MTLR"]
    for cfg, ref in ((CL.baza_code(), "baza"), (CL.zaplata()[0], "R-040-zap"), (CL.zaplata()[1], "R-005-zap")):
        pos, params, *_ = CR.run_group([cfg], 2, t)[cfg.name]
        ok, info, p_ok = C._sprav_equal(cfg.name, pos, CR.params_frame(cfg, params), t)
        assert ok and p_ok, (ref, info)


@pytest.mark.skipif(not SLOW, reason="TREND_SLOW=1")
def test_check_ok():
    import chest_check as CK
    assert CK.check() == []
