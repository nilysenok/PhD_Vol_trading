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
    assert len(CL.all_cfgs()) == 24 + 12 + 10 + 8 + 10 + 8 + 6 + 2                   # круг 3 добавил 10 вариантов (№ 39–48), круг 4 — 8 (№ 49–56), круг 5 — 10 (№ 57–66), Л17: круг 6 — 8 (№ 67–74), круг 7 — 6 (№ 75–80); счёт кругов 1–2 не менялся
    assert [c.num for c in CL.krug1() + cs] == list(range(1, 37))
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


# ───────────── круг 3 (Л14): карточка, избыточный критерий, веса, ранги, группы ─────────────
def test_krug3_matches_card():
    cs = CL.krug3()
    assert [c.num for c in cs] == list(range(39, 49)) and len({c.name for c in cs}) == 10
    by = {c.name: c for c in cs}
    assert by["RX-040"].criterion == "excess" and not by["RX-040"].common
    assert by["OBX-040"].common == "rankx" and by["OBX-040"].comm == 0.0040 and by["OBX-005"].comm == 0.0005
    assert by["UST-OB-040"].common == "ust" and by["UST-OB-040"].criterion == "ust" and not by["UST-OB-040"].main_filter
    assert [by[n].common for n in ("OBG-040", "OBM-040", "OBH-040", "SEK-040", "OBE-040")] == ["cell", "rank_med", "rank_p80", "sector", "rankw"]
    assert by["OB100-040"].ensemble == "vote100" and by["OB100-040"].common == "rank" and all(c.bar == "excl" for c in cs)
    assert CL.free_decisions(by["SEK-040"]) == 20 and CL.free_decisions(by["OBX-040"]) == 4 and CL.free_decisions(by["RX-040"]) == 68


def test_groups_partition_all_tickers_and_mutation_swapped_group():
    allt = [t for ts in CL.GROUPS.values() for t in ts]
    assert sorted(allt) == sorted(CS.AI.L.TICKERS) and len(allt) == len(set(allt)) == 17 and [len(v) for v in CL.GROUPS.values()] == [3, 3, 3, 3, 5]
    assert CL.group_of("LKOH") == "нефть и газ" and CL.group_of("LSRG") == "прочие"
    with pytest.raises(KeyError):
        CL.group_of("XXXX")


def _pools_n(tk, n):
    s = [({"dc_window": 10 + i}, {"initial_sl_mult": 2.0}, {"consec_entry": 1}) for i in range(n)]
    return {t: {("S3", 2022): {"pool": [(*x, 0.0) for x in s]}} for t in tk}


def test_sector_choice_uses_own_group_and_swapped_group_is_caught():
    tk = ["LKOH", "TATN", "SBER", "VTBR"]
    pools = _pools_n(tk, 2)
    best0 = (1.0, 0.0)                                                                # набор 0 лучший у нефти, набор 1 — у финансов
    ev = {t: {("S3", 2022): [(best0[0 if t in CL.GROUPS["нефть и газ"] else 1] if i == 0 else best0[1 if t in CL.GROUPS["нефть и газ"] else 0], np.array([1.0]), -0.1)
                             for i in range(2)]} for t in tk}
    cfg = replace(CFG, common="sector")
    ch = CR.choose_common(cfg, pools, ev, tk)
    assert ch[("S3", 2022)]["нефть и газ"][0][0] == {"dc_window": 10} and ch[("S3", 2022)]["финансы"][0][0] == {"dc_window": 11}
    assert CR.chosen_for(cfg, ch, "LKOH")[("S3", 2022)][0][0] == {"dc_window": 10}
    assert CR.chosen_for(cfg, ch, "SBER")[("S3", 2022)][0][0] == {"dc_window": 11}
    wrong = CR.choose_common(replace(CFG, common="rank"), pools, ev, tk)[("S3", 2022)]   # мутация: все в одной группе — наборы общие, разницы нет
    assert wrong[0][0] != ch[("S3", 2022)]["нефть и газ"][0][0] or wrong[0][0] != ch[("S3", 2022)]["финансы"][0][0]
    assert CR.chosen_for(replace(cfg, common="rank"), ch, "LKOH") is ch                # у не отраслевых способов наборы общие


def test_excess_sharpe_known_answer_and_mutations():
    lr, rf, cd = np.array([0.01, -0.01, 0.02, 0.0]), np.full(4, 0.10), np.array([1.0, 1.0, 3.0, 1.0])
    pos = np.ones(4)
    want = (0.005 - 0.10 / 365 * 1.5) / np.sqrt(5e-4 / 3) * np.sqrt(252)               # total = [.01, -.01, .02, 0]; excess = total − rf/365·cd
    assert CS.excess_sharpe(pos, lr, 0.0, rf, cd) == pytest.approx(want)
    assert CS.excess_sharpe(np.zeros(4), lr, 0.0, rf, cd) == pytest.approx(0.0)       # вне рынка: total = ставка, избыточная доходность 0
    assert CS.excess_sharpe(-pos, lr, 0.0, rf, cd) < 0 < want                         # перепутанный знак позиции
    assert CS.excess_sharpe(pos, lr, 0.0, rf * 2, cd) < want                          # ставка входит в числитель
    assert CS.excess_sharpe(pos, lr, 0.01, rf, cd) < want                             # комиссия за вход вычтена
    assert CS.excess_sharpe(pos, np.zeros(4), 0.0, rf, cd) == 0.0                     # пустая лента (нулевой разброс) — 0, не inf и не nan


def test_train_rate_cuts_at_jan_1_Y_and_cal_days(mods):
    df = synth()
    kr = pd.Series(0.05, index=pd.bdate_range("2013-09-13", "2026-02-27"))
    kr[kr.index >= "2023-01-01"] = 0.30                                              # скачок ставки ровно с года Y
    c = CS.Ctx(mods[0], mods[1], df, "SYN", kr)
    s, te, me = CS.window(c, 2023, CFG)
    rf, cd = CS.train_rate(c, s, me, 2023)
    assert len(rf) == me - s and np.all(rf == 0.05) and cd[0] == 1.0 and set(cd) <= {1.0, 3.0}
    assert cd[1:].sum() == (c.dates[me - 1] - c.dates[s]).days
    leaky = float(kr[kr.index.year == 2023].mean())                                  # мутация: ставка года Y вместо ставки до 1 января Y
    assert leaky == 0.30 and not np.allclose(rf, leaky)
    kr2 = kr.copy()
    kr2[kr2.index >= "2023-01-01"] = 0.99
    c2 = CS.Ctx(mods[0], mods[1], df, "SYN", kr2)
    assert np.array_equal(CS.train_rate(c2, s, me, 2023)[0], rf)                     # значения с 1 января Y ни на что не влияют
    with pytest.raises(ValueError):
        CS.train_rate(CS.Ctx(mods[0], mods[1], df, "SYN"), s, me, 2023)


def test_excess_selection_ignores_rates_from_year_Y_but_uses_earlier_rates(mods):
    df = synth()
    kr = pd.Series(0.05, index=pd.bdate_range("2013-09-13", "2026-02-27"))
    cfg = replace(CFG, criterion="excess")

    def top(k):
        c = CS.Ctx(mods[0], mods[1], df, "SYN", k)
        return [x[3] for x in CS.select(c, "S3", cfg, *CS.window(c, 2023, cfg), Y=2023)["top10"]]
    base = top(kr)
    after = kr.copy()
    after[after.index >= "2023-01-01"] = 0.40
    before = kr.copy()
    before[before.index < "2023-01-01"] = 0.40
    assert top(after) == base and top(before) != base


def test_extra_rankx_is_excess_sharpe_and_rate_dates(mods):
    df = synth()
    kr = pd.Series(0.07, index=pd.bdate_range("2013-09-13", "2026-02-27"))
    c = CS.Ctx(mods[0], mods[1], df, "SYN", kr)
    ep = mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0]
    st = [({"dc_window": 20}, mods[1].TREND_RM_GRID_V4[0], ep)]
    cfg = replace(CFG, common="rankx")
    rec = CS.eval_sets(c, "S3", st, cfg, 2023)[0]
    s, te, me = CS.window(c, 2023, cfg)
    pos = c.exec_("S3", st[0][0], c.bt("S3", st[0][0], st[0][1], te), ep)
    mask = CS.make_mask(c.n, s, me)
    assert rec[3] == pytest.approx(CS.excess_sharpe(pos[mask], c.lr[mask], cfg.comm, *CS.train_rate(c, s, me, 2023))) and rec[3] != rec[0]


def test_weighted_sharpe_known_answer_and_mutations():
    assert CL.HALF_LIFE == 2 * 252
    x = np.array([0.0, 3.0])                                                         # half_life 1: веса 0,5 и 1 → mu 2, дисперсия 4,5
    assert CS.weighted_sharpe(x, 1) == pytest.approx(2 / np.sqrt(4.5) * np.sqrt(252))
    assert CS.weighted_sharpe(x[::-1], 1) != pytest.approx(CS.weighted_sharpe(x, 1))   # мутация: вес старых дней больше
    y = np.array([0.01, -0.02, 0.03, 0.0, 0.015])
    assert CS.weighted_sharpe(y, 1e12) == pytest.approx(y.mean() / y.std(ddof=1) * np.sqrt(252))   # равные веса — обычный Шарп
    assert CS.weighted_sharpe(np.zeros(5), 504) == 0.0


def test_cell_sharpes_known_answer():
    net = np.array([0.01, 0.03, -0.02, 0.0, 0.0, 0.5])
    yrs = np.array([2020, 2020, 2021, 2021, 2021, 2022])
    out = CS.cell_sharpes(net, yrs)
    assert out[0] == pytest.approx(0.02 / np.std([0.01, 0.03], ddof=1) * np.sqrt(252))
    assert out[1] == pytest.approx(np.mean([-0.02, 0, 0]) / np.std([-0.02, 0, 0], ddof=1) * np.sqrt(252)) and np.isnan(out[2])   # один день — NaN


def _ev_sets(vals, n_sets=None):
    """Записи критериев (Шарп, суммы по годам, просадка) по наборам из списка Шарпов."""
    return [(float(v), np.array([1.0]), -0.1) for v in vals]


def test_rank_median_p80_vs_mean_known_answer_and_median_replaced_by_mean():
    R = np.array([[1, 1, 1, 5, 5], [2, 2, 2, 2, 2], [3, 3, 3, 1, 1], [4, 4, 4, 3, 3], [5, 5, 5, 4, 4]], float)
    tk = list("ABCDE")
    pools = _pools_n(tk, 5)
    ev = {t: {("S3", 2022): _ev_sets(-R[:, j])} for j, t in enumerate(tk)}
    pick = lambda common: CR.choose_common(replace(CFG, common=common), pools, ev, tk)[("S3", 2022)]   # noqa: E731
    assert pick("rank")[0][0] == {"dc_window": 11} and pick("rank")[0][3] == pytest.approx(2.0)          # средний ранг: набор B (2,0 против 2,6 у A)
    assert pick("rank_med")[0][0] == {"dc_window": 10} and pick("rank_med")[0][3] == pytest.approx(1.0)  # медиана рангов A = 1
    assert pick("rank_p80")[0][0] == {"dc_window": 11} and pick("rank_p80")[0][3] == pytest.approx(2.0)  # 80-й процентиль: у A — 5, у B — 2
    assert pick("rank_med")[0][0] != pick("rank")[0][0]                              # медиана заменена средним — результат другой
    r = CR.rank_stat(-R, "p80")
    assert list(r) == pytest.approx([5, 2, 3, 4, 5])                                 # линейная интерполяция: позиция 0,8·4 = 3,2 в отсортированных рангах


def test_cell_rank_differs_from_ticker_rank():
    tk = ["A", "B"]
    pools = _pools_n(tk, 3)
    cells = {"A": [[3.0, -1.0], [0.0, 2.0], [1.0, 1.0]], "B": [[0.5], [0.4], [0.1]]}
    sharpe = {"A": [0.1, 0.5, 0.3], "B": [0.5, 0.4, 0.1]}
    ev = {t: {("S3", 2022): [(sharpe[t][i], np.array([1.0]), -0.1, np.array(cells[t][i])) for i in range(3)]} for t in tk}
    cell = CR.choose_common(replace(CFG, common="cell"), pools, ev, tk)[("S3", 2022)]
    rank = CR.choose_common(replace(CFG, common="rank"), pools, ev, tk)[("S3", 2022)]
    assert cell[0][0] == {"dc_window": 10} and cell[0][3] == pytest.approx(5 / 3)    # ранги по трём ячейкам набора 0: 1, 3, 1
    assert rank[0][0] == {"dc_window": 11} and rank[0][3] == pytest.approx(1.5)


def test_rankx_and_rankw_use_fourth_element_not_sharpe():
    tk = ["A", "B"]
    pools = _pools_n(tk, 2)
    ev = {t: {("S3", 2022): [(1.0, np.array([1.0]), -0.1, 0.0), (0.0, np.array([1.0]), -0.1, 2.0)]} for t in tk}   # по Шарпу лучше набор 0, по 4-му — набор 1
    assert CR.choose_common(replace(CFG, common="rank"), pools, ev, tk)[("S3", 2022)][0][0] == {"dc_window": 10}
    for c in ("rankx", "rankw"):
        assert CR.choose_common(replace(CFG, common=c), pools, ev, tk)[("S3", 2022)][0][0] == {"dc_window": 11}


def test_vote100_picks_hundred_and_combines_by_majority():
    pools = _pools_n(["A"], 120)
    ev = {"A": {("S3", 2022): _ev_sets(range(120))}}
    r = CR.choose_common(replace(CFG, common="rank", ensemble="vote100"), pools, ev, ["A"])[("S3", 2022)]
    assert len(r) == 100 and r[0][0] == {"dc_window": 129}
    s = np.zeros((100, 2))
    s[:51, 0], s[:50, 1] = 1.0, 1.0
    assert list(CS.combine(s, "vote100")) == [1.0, 0.0] and CS.NSETS["vote100"] == 100


def test_krug3_text_and_diag_known_answers():
    import chest_k3 as K3
    S = np.array([[1.0, 5.0], [3.0, 4.0], [2.0, 3.0], [0.0, 9.0], [4.0, 1.0]])
    assert list(K3.pick_sets(S, "oracle")) == [4, 3] and list(K3.pick_sets(S, "q75")) == [1, 0]
    Pt = np.array([[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, 0.0, 0.0]])
    assert list(K3.picked_positions(Pt, [(0, 2), (2, 4)], [1, 0])) == [-1.0, -1.0, 1.0, 1.0]
    year = np.array([[0.0], [1.0], [2.0], [3.0]])
    assert K3.top_pct([9, 8, 0, 0], year, 0, topn=2) == pytest.approx((0.125 + 0.375) / 2)      # лучшие по обучению — наборы 0, 1: процентили 0,125 и 0,375
    assert K3.top_pct([0, 0, 8, 9], year, 0, topn=2) == pytest.approx((0.875 + 0.625) / 2)
    assert list(K3.common_top({"A": np.array([3.0, 2.0, 1.0]), "B": np.array([0.0, 2.0, 1.0])}, 1)) == [1]    # средние ранги наборов 0, 1, 2: 2; 1,5; 2,5


# ───────────── круг 4 (Л15): карточка, META, стягивание, бутстрап, «без бумаги», сдвиг, DSR N = 56 ─────────────
def test_krug4_matches_card():
    cs = CL.krug4()
    assert [c.num for c in cs] == list(range(49, 57)) and len({c.name for c in cs}) == 8 and all(c.bar == "excl" for c in cs)
    by, allc = {c.name: c for c in cs}, CL.all_cfgs()
    assert by["META-040"].derived == "meta" and by["OBSH-040"].derived == "blend" and not any(c.derived for c in CL.krug1() + CL.krug2() + CL.krug3())
    assert by["OB1-040"].ensemble == "single" and by["OB1-040"].common == "rank" and CS.NSETS["single"] == 1
    assert by["OBW-040"].pool == "grid" and by["OBW-040"].common == "rank" and allc["OB-040"].pool == "top30"
    assert [by[n].comm for n in ("OB-020", "OB-080", "OBM-080")] == [0.0020, 0.0080, 0.0080] and by["OBM-080"].common == "rank_med"
    assert by["OBU30-040"].ensemble == "mean30" and CS.NSETS["mean30"] == 30 and CS.STEP["mean30"] == 30
    assert CL.META_RULES == ("R-040", "O3-040", "OB-040", "UZ-040", "VSE-SR") and all(n in allc for n in CL.META_RULES)
    assert [c.num for c in CL.krug1() + CL.krug2() + CL.krug3() + cs] == list(range(1, 37)) + list(range(39, 57))
    assert len({by["OB1-040"].sel_key(), by["OBU30-040"].sel_key(), allc["OB-040"].sel_key()}) == 1                # делят отбор с OB-040
    assert by["OBW-040"].sel_key() != allc["OB-040"].sel_key() and by["OB-080"].sel_key() == by["OBM-080"].sel_key() != by["OB-020"].sel_key()
    assert [CL.free_decisions(by[n]) for n in ("OB1-040", "OBW-040", "OBSH-040")] == [4, 4, 4]
    assert "пул кандидатов — вся грубая сетка" in by["OBW-040"].describe() and by["OB1-040"].describe().count("без ансамбля") == 1


def test_pseudo_years_rows_window_and_grid_pool(mods):
    c = ctx_of(mods, synth())
    sel, arrs = CS.stage1(c, replace(CFG, lit=True, comm=0.0, years=(2019, 2020)), ["single"])
    rows = CS.final_rows(c, arrs["single"])
    assert {r[5] for r in rows} == {2019, 2020} and {r[1] for r in rows} == {"S3_Donchian", "S4_Supertrend"}
    for Y in (2019, 2020, 2021):                                                     # псевдо-годы: окно обучения заканчивается до 1 января Y
        assert c.dates[CS.window(c, Y, CFG)[2] - 1] < pd.Timestamp(f"{Y}-01-01")
    assert len(CS.grid_pool(c, "S3")) == 4 * 118 and len(CS.grid_pool(c, "S4")) == 12 * 118
    assert all(x[2] == CS.grid_pool(c, "S3")[0][2] for x in CS.grid_pool(c, "S3"))        # исполнение — первый элемент сетки у всех


def _syn_pos(means, seed, tickers=("A", "B")):
    """Позиции 1 на все дни 2019–2022; дневная доходность — нормальная, среднее по годам из means {год: среднее}."""
    d, rows = pd.bdate_range("2019-01-01", "2022-12-30"), []
    for s in ("S3", "S4"):
        for t in tickers:
            g = np.random.default_rng((seed, ord(s[1]), ord(t))).normal(0, 0.005, len(d)) + np.array([means[x.year] for x in d])
            rows.append(pd.DataFrame({"date": d, "ticker": t, "strategy": s, "year": d.year, "position": 1.0, "daily_gross_return": g}))
    return pd.concat(rows, ignore_index=True)


def test_meta_chooses_by_years_before_Y_only_and_mutation_including_Y():
    import chest_k4 as K4
    good = _syn_pos({2019: 0.002, 2020: 0.002, 2021: 0.002, 2022: -0.004}, 1)       # хорош на прошлом, плох в году Y = 2022
    bad = _syn_pos({2019: -0.002, 2020: -0.002, 2021: -0.002, 2022: 0.050}, 2)      # плох на прошлом, очень хорош в году Y
    t = K4.past_table({"good": good, "bad": bad}, years=(2022,))
    assert K4.choice_of(t) == {("S3", 2022): "good", ("S4", 2022): "good"}
    assert (t.groupby(["strategy", "rule"])["n_days"].first() == len(pd.bdate_range("2019-01-01", "2021-12-31"))).all()       # три года, не четыре
    bad_y = bad.assign(daily_gross_return=np.where(bad["date"] >= "2022-01-01", 5.0, bad["daily_gross_return"]))              # порча года Y ничего не меняет
    assert K4.past_table({"good": good, "bad": bad_y}, years=(2022,)).equals(t)
    mut = K4.past_table({"good": good, "bad": bad}, years=(2023,))                   # мутация: прошлое включает год Y (оценка «до 1 января Y + 1»)
    assert K4.choice_of(mut) == {("S3", 2023): "bad", ("S4", 2023): "bad"} and K4.choice_of(mut) != {("S3", 2023): "good", ("S4", 2023): "good"}
    with pytest.raises(ValueError):
        K4.choice_of(pd.DataFrame([{"strategy": "S3", "test_year": 2022, "rule": r, "chosen": 1} for r in "ab"]))


def _raw(rule_pos, years=(2022, 2023)):
    rows = [(f"{y}-01-03", "S3_Donchian", "daily", "A", "A", y, rule_pos, rule_pos * 0.01) for y in years]
    return pd.DataFrame(rows, columns=["date", "strategy", "tf", "ticker", "approach", "test_year", "position", "daily_gross_return"]).assign(date=lambda d: pd.to_datetime(d["date"]))


def test_assemble_meta_takes_year_from_chosen_rule_and_blend_is_half_and_half():
    import chest_k4 as K4
    a, b = _raw(1.0), _raw(-1.0)
    m = K4.assemble_meta({("S3", 2022): "a", ("S3", 2023): "b"}, {"a": a, "b": b})
    assert list(m["position"]) == [1.0, -1.0] and list(m["test_year"]) == [2022, 2023]
    assert list(K4.assemble_meta({("S3", 2022): "b", ("S3", 2023): "a"}, {"a": a, "b": b})["position"]) == [-1.0, 1.0]
    bl = K4.assemble_blend(_raw(1.0), _raw(0.0))                                     # стягивание: ½ · 1 + ½ · 0
    assert list(bl["position"]) == [0.5, 0.5] and list(bl["daily_gross_return"]) == pytest.approx([0.005, 0.005])
    assert list(K4.assemble_blend(_raw(1.0), _raw(-1.0))["position"]) == [0.0, 0.0] and list(K4.assemble_blend(_raw(1.0), _raw(0.0), w=1.0)["position"]) == [1.0, 1.0]
    with pytest.raises(ValueError):                                                  # наборы строк разные — ошибка, а не молчаливое объединение
        K4.assemble_blend(_raw(1.0), _raw(0.0, years=(2022,)))


def test_block_bootstrap_blocks_seed_and_coverage_and_mutation_without_blocks():
    import chest_boot as CB
    idx = CB.block_indices(100, 20, 50, np.random.default_rng(1))
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() <= 99
    assert (np.diff(idx[:, :20], axis=1) == 1).all() and (np.diff(idx[:, 20:40], axis=1) == 1).all()   # внутри блока дни идут подряд
    assert (np.diff(CB.block_indices(100, 1, 50, np.random.default_rng(1))[:, :20], axis=1) != 1).any()       # блок 1 — перемешивание: подряд не идут
    x = np.random.default_rng(5).normal(0.001, 0.01, 800)
    a, b = CB.boot_stats(x, x, x, repeats=200), CB.boot_stats(x, x, x, repeats=200)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all() and not (CB.boot_stats(x, x, x, seed=1, repeats=200)[0] == a[0]).all()   # seed воспроизводит
    true_sr, hits = 0.0008 / 0.01 * np.sqrt(252), 0
    for k in range(40):                                                              # интервал содержит истинный Шарп в большинстве независимых синтетик
        y = np.random.default_rng(100 + k).normal(0.0008, 0.01, 1000)
        sh, rt = CB.boot_stats(y, y, y, repeats=300)
        s = CB.summarize(sh, rt, 0.0)
        hits += s["sharpe_lo"] <= true_sr <= s["sharpe_hi"]
    assert hits / 40 >= 0.75
    reg = np.concatenate([np.random.default_rng(k).normal(0.004 * (-1) ** k, 0.005, 60) for k in range(20)])      # режимы по 60 дней: блоки сохраняют разброс
    w = lambda blk: np.subtract(*np.percentile(CB.boot_stats(reg, reg, reg, block=blk, repeats=400)[0], [95, 5]))  # noqa: E731
    assert w(20) > 1.4 * w(1)                                                        # бутстрап без блоков (мутация) занижает интервал на сериях с режимами
    s = CB.summarize(np.array([-1.0, 0.5, 1.0, 2.0]), np.array([1.0, 2.0, 3.0, 4.0]), 0.9)
    assert s["share_above_target"] == 0.5 and s["share_above_zero"] == 0.75


def _st_state(ranks, extra=False):
    """Состояние отбора для трёх наборов и бумаг A…: ранги наборов (строка = набор) по бумагам → Шарп = −ранг; extra — набор 99 только в пуле последней бумаги, лучший у всех."""
    sy, tk = ("S3", 2022), list("ABCD")[:len(ranks[0])]
    base = [({"dc_window": 10 + i}, {"initial_sl_mult": 2.0}, {"consec_entry": 1}) for i in range(len(ranks))]
    ext = [({"dc_window": 99}, {"initial_sl_mult": 2.0}, {"consec_entry": 1})]
    pools = {t: {sy: {"pool": [(*x, 0.0) for x in base + (ext if extra and t == tk[-1] else [])]}} for t in tk}
    union = {sy: CR.union_sets(pools, sy, tk)}
    evals = {t: {sy: _ev_sets([-ranks[i][j] for i in range(len(ranks))] + ([10.0] if extra else []))} for j, t in enumerate(tk)}
    return {"pools": pools, "union": union, "evals": evals, "dates": {t: {} for t in tk}}, sy


def test_without_ticker_second_way_excludes_ticker_from_selection_and_pool():
    import chest_stab as ST
    ranks = [[2, 3, 2, 2], [1, 1, 3, 3], [3, 2, 1, 1]]                               # средние ранги наборов: 2,25; 2,0; 1,75 → с D лучший 12; без D: 2,33; 1,67; 2,0 → лучший 11
    st, sy = _st_state(ranks)
    cfg = replace(CFG, common="rank")
    first = lambda ex: ST.choose_without(cfg, st, ex)[0][sy][0][0]               # noqa: E731
    assert first(None) == {"dc_window": 12} and first("D") == {"dc_window": 11} and first("A") == {"dc_window": 12}
    assert ST.choose_without(cfg, st, "D")[1] == ["A", "B", "C"] and first("D") != first(None)    # мутация «бумага не исключена из отбора» дала бы 12
    st2, sy = _st_state(ranks, extra=True)                                           # набор 99 — только в пуле D и лучший у всех
    assert ST.choose_without(cfg, st2, None)[0][sy][0][0] == {"dc_window": 99}
    out = ST.choose_without(cfg, st2, "D")[0][sy]
    assert all(x[0] != {"dc_window": 99} for x in out) and out[0][0] == {"dc_window": 11}   # пул остальных бумаг: набор D недоступен, ранги — по A, B, C
    full = [({"dc_window": w}, {"r": 1}, {"e": 1}) for w in (10, 11, 12)]
    assert ST.reindex_evals(["e10", "e11", "e12"], full, [full[2], full[0]]) == ["e12", "e10"]       # критерии подмножества пула — по ключу набора, не по номеру


def test_without_ticker_first_way_drops_only_that_ticker(monkeypatch):
    import chest_itog as IT
    seen = []
    monkeypatch.setattr(IT, "port_stats", lambda pos: seen.append(sorted(pos["ticker"].unique())) or {s: (1.0, 2.0) for s in CL.STRATS})
    pos = pd.DataFrame({"ticker": list("ABC") * 2, "strategy": "S3"})
    r = IT.without_a(pos, tickers=list("ABC"))
    assert seen == [["B", "C"], ["A", "C"], ["A", "B"]] and list(r["excluded"].unique()) == list("ABC") and (r["n_tickers"] == 2).all()
    assert set(r["way"]) == {"портфель"} and len(r) == 6


def test_shift_one_step_edges_only_chosen_strategy_and_mutation():
    import chest_stab as ST
    vals = [10, 15, 20, 25]
    sets = [({"dc_window": v}, {"r": 1}, {"e": 1}, 0.5) for v in (10, 20, 25)]
    up, m_up = ST.shift_sets(sets, vals, "dc_window", 1)
    dn, m_dn = ST.shift_sets(sets, vals, "dc_window", -1)
    assert [x[0]["dc_window"] for x in up] == [15, 25, 25] and m_up == 2 and [x[0]["dc_window"] for x in dn] == [10, 15, 20] and m_dn == 2
    assert all(x[1] == {"r": 1} and x[2] == {"e": 1} and x[3] == 0.5 for x in up) and sets[0][0] == {"dc_window": 10}           # остальное и исходные наборы не тронуты
    ch = {"A": {("S3", 2022): sets, ("S4", 2022): [({"atr_period": 10, "multiplier": 3.0}, {}, {}, 0.0)]}}
    res, moved, total = ST.shifted(ch, "S3", vals, "dc_window", 1)
    assert list(res["A"]) == [("S3", 2022)] and (moved, total) == (2, 3)             # другая стратегия убрана
    assert [x[0]["dc_window"] for x in res["A"][("S3", 2022)]] == [15, 25, 25] != [x[0]["dc_window"] for x in sets]   # мутация «ничего не сдвигать» отличается
    assert ST.same_set({"a": 25.0, "b": None}, {"a": 25}) and not ST.same_set({"a": 25, "b": 1}, {"a": 25})


def test_restore_params_reproduces_grid_values_and_types(mods):
    import chest_stab as ST
    ch = ST.restore(CL.OUT / "OB-040" / "params.csv", *mods)
    assert sorted(ch) == sorted(CS.AI.L.TICKERS) and all(len(v) == 8 for v in ch.values())          # 2 стратегии × 4 года
    sets = ch["SBER"][("S3", 2024)]
    assert len(sets) == 10 and all(isinstance(x[0]["dc_window"], int) for x in sets)                  # тип значения — из сетки кода (int), не float из csv
    assert all(any(ST.same_set(x[1], g) for g in mods[1].TREND_RM_GRID_V4) for x in sets)


def test_dsr_with_56_trials_is_harsher_than_with_36_and_trials_frame_requires_56():
    import chest_itog as IT
    tr = np.random.default_rng(3).normal(0.0, 0.3, 56)
    d56, s56 = K2.dsr(0.9, tr, 1000, 0.0, 3.0, n_trials=56)
    d36, s36 = K2.dsr(0.9, tr[:36], 1000, 0.0, 3.0, n_trials=36)
    assert s56 > s36 > 0 and d56 < d36
    with pytest.raises(SystemExit):
        IT.trials_frame(pd.DataFrame({"name": [f"v{i}" for i in range(55)]}))
    with pytest.raises(SystemExit):
        IT.trials_frame(pd.DataFrame({"name": ["a"] * 56}))


def test_honest_rows_over_all_trials_and_krug4_counter_known_answers():
    import chest_doc4 as D4
    import chest_itog as IT
    import chest_itog_doc as ID
    h1, h2 = list(K2.HALVES)
    mk = lambda n, a, b, f: [{"name": n, "half": h1, "mera_pct": a, "free": f, **{f"{s}_{k}": 0.0 for s in CL.STRATS for k in CL.IND}},  # noqa: E731
                             {"name": n, "half": h2, "mera_pct": b, "free": f, **{f"{s}_{k}": 0.0 for s in CL.STRATS for k in CL.IND}}]
    sp = pd.DataFrame(mk("x", 10.0, 50.0, 68) + mk("y", 20.0, 15.0, 4) + mk("z", 30.0, 40.0, 0))
    hh = IT.honest_rows(sp)
    assert list(hh["name"]) == ["x", "y"] and list(hh["rank_on_eval"]) == [3, 2] and list(hh["n_trials"]) == [3, 3]       # как test_honest_half: выбор по одной половине, место на другой
    r = pd.DataFrame({"num": [1, 25, 39, 49], "mera_pct": [100.0, 100.0, 100.0, 100.0]})
    assert D4.counter(r) == (100.0, 100.0, 3) and D4.counter(r.assign(mera_pct=[100.0, 100.0, 100.0, 90.0])) == (100.0, 90.0, 0)
    assert D4.counter(r.assign(mera_pct=[100.0, 99.0, 98.0, 97.0])) == (98.0, 97.0, 0)
    assert D4.counter(r.assign(mera_pct=[100.0, 100.0 - 1e-12, 100.0, 100.0]))[2] == 3          # равенство в пределах 1e-9 — не улучшение
    assert ID.planka_of(4.9) == "≤ 5 %" and ID.planka_of(-10.0) == "≤ 10 %" and ID.planka_of(20.1) == "вне 20 %"


def test_ensemble_single_and_mean30_known_answers():
    s = np.arange(40, dtype=float)[:, None] * np.ones((40, 2))
    assert list(CS.combine(s, "single")) == [0.0, 0.0] and list(CS.combine(s, "mean30")) == [14.5, 14.5] and list(CS.combine(s, "mean10")) == [4.5, 4.5]


# ───────────── круг 5 (Л16): карточка, комиссия отбора, rank_medx, общий генератор сводки, итог по числу попыток ─────────────
def test_krug5_matches_card_and_circles_registry():
    cs, allc = CL.krug5(), CL.all_cfgs()
    by = {c.name: c for c in cs}
    assert [c.num for c in cs] == list(range(57, 67)) and len(by) == 10 and all(c.bar == "excl" and not c.derived and c.window in ("expand", "fixed") for c in cs)
    assert [by[n].comm for n in ("OBM-120", "OBM-160", "OB-120", "OBW-080", "OBWM-080", "OBK-080", "OBU10-080", "R-080", "OBMF21-080", "OBMX-080")] == [
        0.0120, 0.0160, 0.0120, 0.0080, 0.0080, 0.0080, 0.0080, 0.0080, 0.0080, 0.0080]
    assert [by[n].common for n in by] == ["rank_med", "rank_med", "rank", "rank", "rank_med", "rank_rr", "rank", "", "rank_med", "rank_medx"]
    assert by["OBW-080"].pool == by["OBWM-080"].pool == "grid" and by["OBU10-080"].ensemble == "mean10" and by["OBMF21-080"].window == "fixed"
    assert not by["R-080"].common and by["R-080"].sel_key() != allc["OBM-080"].sel_key()
    assert [c.num for f in CL.circles().values() for c in f()] == list(range(1, 37)) + list(range(39, 81)) and len(allc) == 80      # Л17: круги 6, 7 дописаны (было 66 → 80 с «-zap»)
    assert [c.num for n, f in CL.circles().items() if n <= 5 for c in f()] == list(range(1, 37)) + list(range(39, 67))              # круги 1–5 — прежние номера
    assert [CL.free_decisions(by[n]) for n in by] == [4, 4, 4, 4, 4, 4, 4, 68, 1, 4]
    assert "комиссия отбора 1.20 %" in by["OBM-120"].describe() and "медианный ранг по бумагам по избыточному Шарпу" in by["OBMX-080"].describe()
    assert allc["OBM-080"].describe() == ("окно: с начала данных до 1 января Y; комиссия отбора 0.80 %; бар на стыке: исключён; критерий: Шарп после комиссии; "
                                          "основной фильтр вкл; ансамбль: голосование 10; общие параметры на 17 бумаг: медианный ранг по бумагам")       # описание варианта круга 4 не изменилось
    assert [CL.circle_of(x) for x in (1, 2, 24, 25, 39, 56, 57, 66)] == [1, 1, 1, 2, 3, 4, 5, 5]


def test_selection_groups_never_mix_commissions_and_one_twenty_counts_with_one_twenty_not_point_eight(mods):
    groups = {}
    for c in CL.krug5() + [CL.all_cfgs()["OBM-080"]]:                                # как chest.cmd_run: общий отбор у вариантов с равным sel_key
        groups.setdefault(c.sel_key(), []).append(c)
    assert all(len({c.comm for c in g}) == 1 for g in groups.values())
    assert {c.name for c in groups[CL.all_cfgs()["OBM-080"].sel_key()]} == {"OBM-080", "OBK-080", "OBU10-080", "OBMX-080"}
    assert {c.name for c in next(g for g in groups.values() if g[0].name == "OBM-120")} == {"OBM-120", "OB-120"} and any(g[0].name == "OBM-160" for g in groups.values())
    mixed = {}                                                                       # мутация: ключ отбора без комиссии — 1,20 % попало бы в группу с 0,80 %
    for c in CL.krug5() + [CL.all_cfgs()["OBM-080"]]:
        mixed.setdefault(tuple(x for i, x in enumerate(c.sel_key()) if i != 0), []).append(c)
    assert any(len({c.comm for c in g}) > 1 for g in mixed.values())
    c, cfg = ctx_of(mods, synth()), CL.all_cfgs()["OBM-120"]
    ep, rm = mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0], mods[1].TREND_RM_GRID_V4[0]
    st = [({"dc_window": 10}, rm, ep)]
    s, te, me = CS.window(c, 2023, cfg)
    pos = c.exec_("S3", st[0][0], c.bt("S3", st[0][0], rm, te), ep)
    mask = CS.make_mask(c.n, s, me)
    ref = lambda comm: mods[1].calc_sharpe_v4(pos, c.lr, mask, np.sqrt(252), comm)  # noqa: E731
    assert (np.abs(np.diff(pos[mask], prepend=0.0)) > 0).any() and ref(0.0120) != pytest.approx(ref(0.0080))
    assert CS.eval_sets(c, "S3", st, cfg, 2023)[0][0] == pytest.approx(ref(0.0120))          # оценка общих параметров — с комиссией варианта (1,20 %)
    assert CS.score_fn(c, cfg, mask)(pos)[1] == pytest.approx(ref(0.0120))                    # отбор по бумаге — с ней же
    mut = replace(cfg, comm=0.0080)                                                           # мутация: вариант 1,20 % на деле считает с 0,80 %
    assert CS.eval_sets(c, "S3", st, mut, 2023)[0][0] != pytest.approx(CS.eval_sets(c, "S3", st, cfg, 2023)[0][0])
    assert CS.score_fn(c, mut, mask)(pos)[1] != pytest.approx(CS.score_fn(c, cfg, mask)(pos)[1])


def test_rank_medx_is_median_of_excess_sharpe_ranks_not_of_trading_sharpe_and_not_mean():
    R = np.array([[1, 1, 1, 5, 5], [2, 2, 2, 2, 2], [3, 3, 3, 1, 1], [4, 4, 4, 3, 3], [5, 5, 5, 4, 4]], float)   # как в test_rank_median…: медиана A = 1, средний ранг A = 2,6, B = 2
    tk = list("ABCDE")
    pools = _pools_n(tk, 5)
    ev = {t: {("S3", 2022): [(float(R[i, j]), np.array([1.0]), -0.1, float(-R[i, j])) for i in range(5)]} for j, t in enumerate(tk)}    # 4-й элемент — избыточный Шарп; торговый — «наоборот»
    pick = lambda common: CR.choose_common(replace(CFG, common=common), pools, ev, tk)[("S3", 2022)]   # noqa: E731
    assert pick("rank_medx")[0][0] == {"dc_window": 10} and pick("rank_medx")[0][3] == pytest.approx(1.0)       # медиана рангов по избыточному Шарпу
    assert pick("rankx")[0][0] == {"dc_window": 11}                                  # мутация: среднее вместо медианы — другой набор
    assert pick("rank_med")[0][0] != pick("rank_medx")[0][0]                         # мутация: торговый Шарп (элемент 0) вместо избыточного — другой набор
    assert CS.RATE_COMMON == ("rankx", "rank_medx") and CL.all_cfgs()["OBMX-080"].common in CS.RATE_COMMON


def test_extra_rank_medx_is_excess_sharpe_like_rankx(mods):
    kr = pd.Series(0.07, index=pd.bdate_range("2013-09-13", "2026-02-27"))
    c = CS.Ctx(mods[0], mods[1], synth(), "SYN", kr)
    ep = mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0]
    st = [({"dc_window": 20}, mods[1].TREND_RM_GRID_V4[0], ep)]
    a = CS.eval_sets(c, "S3", st, replace(CFG, common="rank_medx"), 2023)[0]
    b = CS.eval_sets(c, "S3", st, replace(CFG, common="rankx"), 2023)[0]
    assert a[3] == pytest.approx(b[3]) and a[3] != a[0]                              # ставка найдена и избыточный Шарп посчитан (без неё — ValueError, как в test_train_rate)


def _reestr_all(mera_by_circle, special=None):
    """Реестр из всех 80 попыток (включая «-zap») с заданной мерой по кругам (круги, которых нет в словаре, — 100,0); special {имя: мера}."""
    rows = []
    for name, c in CL.all_cfgs().items():
        m = (special or {}).get(name, mera_by_circle.get(CL.circle_of(c.num), 100.0))
        row = {col: 1.0 for col in CL.REESTR_COLS}
        row.update(num=c.num, name=name, config=c.describe(), note="", mera_pct=m, planka=CL.planka(m), seconds=10.0)
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=CL.REESTR_COLS)


def test_krug_summary_counter_verdict_known_answers_and_mutations():
    import chest_doc4 as D4
    import chest_krug as KR
    flat = {1: 100.0, 2: 100.0, 3: 100.0, 4: 100.0, 5: 100.0}
    r = _reestr_all(flat)
    assert KR.counter(r[r["num"] > 0], KR.ranges(4))[2] == D4.counter(r[r["num"] > 0])[2] == 3 and KR.counter(r, KR.ranges(5))[2] == 4          # прежний счётчик круга 4 — тот же
    real = {1: 111.5, 2: 111.5, 3: 111.5, 4: 101.5}                                  # как в реестре после круга 4: круг 4 улучшил, счётчик 0
    t = KR.krug_md(5, _reestr_all({**real, 5: 105.0}))
    assert "Кругов подряд без улучшения лучшей меры — 1**" in t and "Правило остановки: продолжение" in t and "Следующий круг (6)" in t and "--run krug6" in t
    assert "круг 5 не улучшил лучшую меру" in t and "Лучшая мера до круга 5: 101.5 %" in t
    t = KR.krug_md(5, _reestr_all({**real, 5: 90.0}))
    assert "Кругов подряд без улучшения лучшей меры — 0**" in t and "круг 5 улучшил лучшую меру" in t and "Правило остановки: продолжение" in t
    t = KR.krug_md(5, _reestr_all({1: 100.0, 2: 90.0, 3: 90.0, 4: 90.0, 5: 90.0}))                                                       # круги 3, 4, 5 без улучшения
    assert "Кругов подряд без улучшения лучшей меры — 3**" in t and "Правило остановки: остановка — три круга подряд без улучшения лучшей меры (круги 3, 4, 5)" in t
    assert "Следующий круг" not in t and "Число попыток N = 66" in t and "Счёт: 24 + 12 + 10 + 8 + 10 + 2 = 66" in t
    assert "Правило остановки: остановка — мера ≤ 5 % достигнута" in KR.krug_md(5, _reestr_all(flat, {"OBMX-080": 4.0}))
    part = r[~r["name"].isin([c.name for c in CL.krug5()][:3])]                                                                           # круг 5 посчитан не весь
    assert "ещё не посчитаны" in KR.krug_md(5, part) and not KR.complete(5, part) and KR.complete(4, part)
    assert D4.krug4_md(r) == D4.krug4_md(r[r["num"] <= 56]) and "Число попыток N = 56" in D4.krug4_md(r)                                 # строки круга 5 текст круга 4 не меняют
    mut = r.copy()                                                                                                                       # мутация: мера круга 5 «потерялась» (≠ реестру) — текст другой
    mut.loc[mut["name"] == "OBM-120", "mera_pct"] = 1.0
    assert KR.krug_md(5, mut) != KR.krug_md(5, r)


def test_trials_frame_and_itog_reuse_follow_registry_not_a_constant(tmp_path, monkeypatch):
    import json
    import chest_itog as IT
    names = list(CL.all_cfgs())
    assert CL.n_expected(names) == 80 and len(IT.trials_frame(pd.DataFrame({"name": names}))) == 80                                    # Л17: 66 → 80 (круги 6, 7)
    cut = lambda *ks: [n for n in names if n not in {c.name for k in ks for c in CL.circles()[k]()}]  # noqa: E731
    assert len(IT.trials_frame(pd.DataFrame({"name": cut(5, 6, 7)}))) == 56 and len(IT.trials_frame(pd.DataFrame({"name": cut(6, 7)}))) == 66    # состояния после кругов 4 и 5 тоже годны
    assert len(IT.trials_frame(pd.DataFrame({"name": cut(7)}))) == 74                                  # после круга 6
    for bad in (names[:-1], [n for n in names if n != "OB-040"], names + ["R-040"]):                  # неполный круг 7 (нет «-zap»), дыра в круге 1, повтор имени
        with pytest.raises(SystemExit):
            IT.trials_frame(pd.DataFrame({"name": bad}))
    with pytest.raises(SystemExit):
        IT.trials_frame(pd.DataFrame({"name": []}))
    assert IT.pfile(66) == "podperiody66.csv" and IT.hfile(66) == "chestnaya_polovina66.csv"
    out, d = tmp_path / "chest", tmp_path / "itog"
    (out / "X").mkdir(parents=True)
    d.mkdir()
    (out / "X" / CR.OUTS[0]).write_bytes(b"pos")
    monkeypatch.setattr(CL, "OUT", out)
    monkeypatch.setattr(IT, "DIR", d)
    assert IT.best_unchanged({"name": "X"}) is None                                  # нет манифеста — считать всё
    for f in IT.HEAVY:
        (d / f).write_text("x")
    man = {"best": "X", "sha256_positions": CR.sha(out / "X" / CR.OUTS[0]), "engine_parts": True}
    (d / "manifest.json").write_text(json.dumps(man))
    assert IT.best_unchanged({"name": "X"}) == man and IT.best_unchanged({"name": "Y"}) is None      # лучший сменился — считать всё
    (out / "X" / CR.OUTS[0]).write_bytes(b"pos2")
    assert IT.best_unchanged({"name": "X"}) is None                                  # позиции лучшего изменились при том же имени — считать всё
    (out / "X" / CR.OUTS[0]).write_bytes(b"pos")
    (d / "sdvig.csv").unlink()
    assert IT.best_unchanged({"name": "X"}) is None                                  # нет прежнего csv — считать всё


# ───────────── Л17: круги 6 и 7 (карточка, порог голосования, доходность на экспозицию, фиксированные точки, среднее по половине сетки, KOMB-3, пул без трейлинга) ─────────────
def test_krug6_krug7_match_card_selection_groups_and_unchanged_descriptions():
    k6, k7, allc = CL.krug6(), CL.krug7(), CL.all_cfgs()
    assert [c.name for c in k6] == ["OBME-080", "OBM-G7-080", "OBM-G10-080", "OBM5-080", "OBM30-080", "OBM1-080", "OBM-060", "OBM-100"] and [c.num for c in k6] == list(range(67, 75))
    assert [c.name for c in k7] == ["UGOL", "UGOL-BT", "LIT-BT", "VSE-MED", "KOMB-3", "OBM-BT-080"] and [c.num for c in k7] == list(range(75, 81)) and len(allc) == 80
    assert [c.comm for c in k6] == [0.0080] * 6 + [0.0060, 0.0100] and all(c.bar == "excl" and not c.derived for c in k6)
    assert [c.common for c in k6] == ["rank_mede"] + ["rank_med"] * 7 and [c.ensemble for c in k6] == ["vote10", "g7", "g10", "vote10", "vote30", "single", "vote10", "vote10"]
    assert (k6[3].window, k6[3].K) == ("lastK", 5) and all(c.window == "expand" for c in k6 if c.name != "OBM5-080")
    base = allc["OBM-080"].sel_key()
    assert {c.name for c in k6 if c.sel_key() == base} == {"OBME-080", "OBM-G7-080", "OBM-G10-080", "OBM30-080", "OBM1-080"}          # общий отбор по бумагам; свой — у № 70, 73, 74
    keys = [allc[n].sel_key() for n in ("LIT", "UGOL", "UGOL-BT", "LIT-BT", "VSE-SR", "VSE-MED", "OBM-080", "OBM-BT-080", "OBM5-080", "OBM-060", "OBM-100")]
    assert len(set(keys)) == len(keys)                                                                               # фиксированные точки, половина сетки, пул без трейлинга — разные отборы
    assert len({k[:-3] for k in keys}) < len(keys)                                                                   # мутация: ключ без point / trail_off / slow слил бы разные варианты
    assert [(c.lit, c.vse, c.point, c.trail_off, c.slow, c.derived) for c in k7[:5]] == [
        (True, False, "ugol", False, False, ""), (True, False, "ugol", True, False, ""), (True, False, "", True, False, ""), (False, True, "", False, True, ""), (False, False, "", False, False, "mean3")]
    assert [CL.free_decisions(c) for c in k7] == [0, 0, 0, 0, 12, 4] and CL.free_decisions(allc["OBM1-080"]) == 4 and len(set(CL.KOMB_PARTS)) == 3 and set(CL.KOMB_PARTS) <= set(allc)
    assert [CL.circle_of(x) for x in (66, 67, 74, 75, 80)] == [5, 6, 6, 7, 7] and CL.circle_nums(6) == (67, 74) and CL.circle_nums(7) == (75, 80)
    assert allc["LIT"].describe() == "без отбора: канал 20 баров; ATR 10 × 3; RM и исполнение — первые значения сеток кода"        # описания прежних вариантов не изменились
    assert allc["VSE-SR"].describe().startswith("без отбора: все комбинации") and allc["OBM-080"].describe().endswith("общие параметры на 17 бумаг: медианный ранг по бумагам")
    assert "не менее 7 из 10" in allc["OBM-G7-080"].describe() and "все 10 наборов" in allc["OBM-G10-080"].describe()
    assert "канал 25 баров; ATR 20 × 3,5" in allc["UGOL"].describe() and "отключённым трейлингом" in allc["UGOL-BT"].describe() and "канал 20 баров" in allc["LIT-BT"].describe()
    assert "только наборы с отключённым трейлингом" in allc["OBM-BT-080"].describe() and "доходности на единицу экспозиции" in allc["OBME-080"].describe()
    assert allc["KOMB-3"].describe().endswith("OB-040, OBW-040, OBM-080 (по трети каждого; дробная)")


def test_gate_vote_known_answers_simple_majority_mutation_and_positions(mods):
    s = np.zeros((10, 6))
    s[:6, 0] = 1.0                                                                    # 6 за при 4 в нуле: простое большинство есть, порога 7 нет
    s[:7, 1] = 1.0                                                                    # ровно 7 за — открыта
    s[:8, 2] = -1.0                                                                   # 8 в короткую — −1
    s[:, 3] = 1.0                                                                     # все 10
    s[:9, 4] = 1.0                                                                    # 9 из 10: порог 7 есть, порога 10 нет
    s[:5, 5], s[5:, 5] = 1.0, -1.0                                                    # 5 / 5 — ни одной стороны
    assert list(CS.gate_vote(s, 7)) == [0.0, 1.0, -1.0, 1.0, 1.0, 0.0] and list(CS.gate_vote(s, 10)) == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert list(CS.combine(s, "g7")) == list(CS.gate_vote(s, 7)) and list(CS.combine(s, "g10")) == list(CS.gate_vote(s, 10))
    assert CS.combine(s, "vote10")[0] == 1.0 != CS.combine(s, "g7")[0]                # прежнее голосование (6 из 10 — больше половины) открыло бы позицию
    assert CS.gate_vote(s, 6)[0] == 1.0 != CS.gate_vote(s, 7)[0]                      # мутация: порог 7 считает простое большинство (6 из 10) — тест выше на такой код упал бы
    with pytest.raises(ValueError):
        CS.gate_vote(s, 5)                                                           # k не больше половины: обе стороны могли бы пройти порог
    with pytest.raises(ValueError):
        CS.gate_vote(s[:6], 7)                                                        # наборов меньше порога
    assert CS.GATE == {"g7": 7, "g10": 10} and CL.all_cfgs()["OBM-G7-080"].ensemble in CS.GATE
    c = ctx_of(mods, synth())                                                         # на настоящих позициях: 7 наборов a + 3 набора b
    ep = mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0]
    a = ({"dc_window": 10}, mods[1].TREND_RM_GRID_V4[0], ep, 0.0)
    b = ({"dc_window": 25}, mods[1].TREND_RM_GRID_V4[5], ep, 0.0)
    end = mods[0]._year_bounds(c.dates, 2024)[0]
    out = CS.positions(c, "S3", [a] * 7 + [b] * 3, ["g7", "g10", "vote10"], end)
    pa, pb = (CS.positions(c, "S3", [x], ["single"], end)["single"] for x in (a, b))
    assert np.array_equal(out["g7"], pa) and np.array_equal(out["g10"], np.where(pa == pb, pa, 0.0)) and not np.array_equal(pa, pb) and not np.array_equal(out["g10"], pa)


def test_ret_per_exposure_known_answers_and_mutations_and_selection_by_it():
    pos, lr = np.array([1.0, 1.0, 0.0, -1.0]), np.array([0.01, 0.02, 0.5, -0.03])
    assert CS.ret_per_exposure(pos * lr, pos) == pytest.approx(0.06 / 3)
    net = pos * lr - np.abs(np.diff(pos, prepend=0.0)) * 0.01                         # [0, 0.02, −0.01, 0.02]: Σ = 0,03; Σ|позиции| = 3
    assert CS.ret_per_exposure(net, pos) == pytest.approx(0.01) and CS.ret_per_exposure(net, -pos) == pytest.approx(0.01)
    assert CS.ret_per_exposure(net, pos / 2) == pytest.approx(0.02)                   # та же доходность при вдвое меньшей экспозиции — вдвое лучше
    assert CS.ret_per_exposure(np.zeros(4), np.zeros(4)) == 0.0 and CS.ret_per_exposure(np.array([]), np.array([])) == 0.0      # пустая лента, нулевая экспозиция
    assert CS.ret_per_exposure(net, pos) != pytest.approx(net.sum() / len(net)) and CS.ret_per_exposure(-net, pos) == pytest.approx(-0.01)   # мутации: деление на число баров; знак
    R = np.array([[1, 1, 1, 5, 5], [2, 2, 2, 2, 2], [3, 3, 3, 1, 1], [4, 4, 4, 3, 3], [5, 5, 5, 4, 4]], float)         # как в test_rank_medx…
    tk = list("ABCDE")
    pools = _pools_n(tk, 5)
    ev = {t: {("S3", 2022): [(float(R[i, j]), np.array([1.0]), -0.1, float(-R[i, j])) for i in range(5)]} for j, t in enumerate(tk)}
    pick = lambda common: CR.choose_common(replace(CFG, common=common), pools, ev, tk)[("S3", 2022)]   # noqa: E731
    assert pick("rank_mede")[0][0] == {"dc_window": 10} and pick("rank_mede")[0][3] == pytest.approx(1.0) and pick("rank_mede")[:3] == pick("rank_medx")[:3]
    assert pick("rankx")[0][0] == {"dc_window": 11} and pick("rank_med")[0][0] != pick("rank_mede")[0][0]       # мутации: среднее вместо медианы; Шарп (элемент 0) вместо доходности на экспозицию


def test_extra_rank_mede_is_return_per_exposure_in_training_mask(mods):
    c = ctx_of(mods, synth())
    ep, rm = mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0], mods[1].TREND_RM_GRID_V4[0]
    st = [({"dc_window": 20}, rm, ep)]
    cfg = replace(CFG, comm=0.0080, common="rank_mede")
    s, te, me = CS.window(c, 2023, cfg)
    pos = c.exec_("S3", st[0][0], c.bt("S3", st[0][0], rm, te), ep)
    mask = CS.make_mask(c.n, s, me)
    want = CS.ret_per_exposure(CS.net_series(c, pos, mask, 0.0080), pos[mask])
    got = CS.eval_sets(c, "S3", st, cfg, 2023)[0]
    assert got[3] == pytest.approx(want) and got[3] != pytest.approx(got[0]) and got[3] != 0.0
    assert got[3] != pytest.approx(CS.ret_per_exposure(CS.net_series(c, pos, mask, 0.0), pos[mask]))       # комиссия отбора 0,80 % входит в доходность
    assert CS.eval_sets(c, "S3", st, replace(cfg, common="rank_med"), 2023)[0][3:] == ()                   # у прежнего способа 4-го элемента нет


def test_fixed_points_values_trail_off_in_code_grid_and_notes_match_code(mods):
    import chest_notes67 as N67
    c, g = ctx_of(mods, synth()), mods[1].TREND_RM_GRID_V4
    ex = mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0]
    assert len(g) == 352 and [i for i, rm in enumerate(g) if rm["trail_atr_mult"] == CS.TRAIL_OFF] == list(range(336, 352)) and CS.TRAIL_OFF == 99.0
    assert sum(CS.is_off(rm) for rm in CS.coarse_rm_of(mods[1])) == 6 and not CS.is_off(g[0]) and CS.trail_off_rm(mods[1]) is g[336]
    assert N67.RM_FIRST == g[0] and N67.RM_OFF == g[336] and N67.EX_FIRST == ex                                     # текст CHEST_KRUG7.md = сетки кода
    by = {x.name: x for x in CL.krug7()}
    ugol = ({"dc_window": 25}, {"atr_period": 20, "multiplier": 3.5})
    lit = ({"dc_window": 20}, {"atr_period": 10, "multiplier": 3.0})
    for name, (sp3, sp4), rm in (("UGOL", ugol, g[0]), ("UGOL-BT", ugol, g[336]), ("LIT-BT", lit, g[336])):
        assert CS.lit_sets(c, "S3", by[name]) == [(sp3, rm, ex, 0.0)] and CS.lit_sets(c, "S4", by[name]) == [(sp4, rm, ex, 0.0)]
    assert CS.lit_sets(c, "S3") == CS.lit_sets(c, "S3", CL.all_cfgs()["LIT"]) == [({"dc_window": 20}, g[0], ex, 0.0)]       # LIT не изменился
    assert all(set(sp) <= set(mods[0].SIGNAL_GRIDS[s]) and all(v in mods[0].SIGNAL_GRIDS[s][k] for k, v in sp.items()) for s, sp in (("S3", ugol[0]), ("S4", ugol[1])))
    p0 = CS.stage1(c, by["UGOL"], ["vote10"])[1]["vote10"]["S3"][2022]
    p1 = CS.stage1(c, by["UGOL-BT"], ["vote10"])[1]["vote10"]["S3"][2022]
    assert not np.array_equal(p0, p1)                                                                                 # отключённый трейлинг меняет позиции


def test_fixed_point_never_reads_training_and_mutation_selection_does(mods, monkeypatch):
    df = synth()
    bad = _corrupt(df, (df["date"] < "2022-01-01").to_numpy())                                                        # порча всего обучения до 2022
    c0, c1 = ctx_of(mods, df), ctx_of(mods, bad)
    for cfg in CL.krug7()[:3]:
        assert all(CS.lit_sets(c0, sid, cfg) == CS.lit_sets(c1, sid, cfg) for sid in ("S3", "S4"))                    # параметры точки от обучения не зависят
    assert _top(mods, df, CFG) != _top(mods, bad, CFG)                                                                # мутация: отбор по обучению на тех же данных даёт другие наборы

    def boom(*a, **k):
        raise AssertionError("фиксированная точка вызвала отбор по обучению")
    monkeypatch.setattr(CS, "select", boom)
    for cfg in CL.krug7()[:3]:
        rec = CS.stage1(c0, cfg, ["vote10"])[0]
        assert all(rec[(sid, Y)]["top10"] and rec[(sid, Y)]["mask_end"] is None for sid in ("S3", "S4") for Y in CL.YEARS)


def test_vse_med_uses_slow_half_only_known_answer_and_mutations(mods):
    c = ctx_of(mods, synth())
    sigs = {sid: mods[0].expand_grid(mods[0].SIGNAL_GRIDS[sid]) for sid in ("S3", "S4")}
    slow = {sid: [sp for sp in v if CS.SLOW_SIG[sid](sp)] for sid, v in sigs.items()}
    assert [sp["dc_window"] for sp in slow["S3"]] == [20, 25] and sorted({sp["multiplier"] for sp in slow["S4"]}) == [3.0, 3.5]
    assert len(slow["S3"]) * 2 == len(sigs["S3"]) and len(slow["S4"]) * 2 == len(sigs["S4"]) and len(slow["S3"]) * 118 == 236 and len(slow["S4"]) * 118 == 708
    ep0, crm = mods[0].expand_grid(mods[1].EXEC_GRID_DAILY)[0], CS.coarse_rm_of(mods[1])
    mk = lambda sps: np.array([c.exec_("S3", sp, c.bt("S3", sp, rm, c.n), ep0) for sp in sps for rm in crm])   # noqa: E731
    g = CS.grid_positions(c, "S3", ["gridmean"], slow=True)["gridmean"]
    assert np.allclose(g, mk(slow["S3"]).mean(axis=0)) and not np.allclose(g, CS.grid_positions(c, "S3", ["gridmean"])["gridmean"])
    fast = [sp for sp in sigs["S3"] if sp["dc_window"] < 20]
    assert not np.allclose(g, mk(fast).mean(axis=0))                                                                  # мутация: быстрая половина вместо медленной
    assert not np.allclose(g, mk([sp for sp in sigs["S3"] if sp["dc_window"] > 20]).mean(axis=0))                      # мутация: «> 20» вместо «≥ 20»
    ref = CS.stage1(c, CL.all_cfgs()["VSE-MED"], ["gridmean"])[1]["gridmean"]
    assert all(np.array_equal(ref["S3"][y], g) for y in CL.YEARS)                                                     # без отбора: одна и та же позиция для всех лет


def test_trail_off_pool_contains_only_trail_off_sets_and_mutations(mods):
    c = ctx_of(mods, synth())
    cfg = CL.all_cfgs()["OBM-BT-080"]
    rec = CS.select(c, "S3", cfg, *CS.window(c, 2023, cfg), Y=2023)
    assert len(rec["pool"]) == 30 and all(CS.is_off(rm) for _, rm, _, _ in rec["pool"] + rec["top10"]) and rec["diag"]["n_coarse_rm"] == 6
    cfg0 = replace(cfg, trail_off=False)
    rec0 = CS.select(c, "S3", cfg0, *CS.window(c, 2023, cfg0), Y=2023)
    assert rec0["diag"]["n_coarse_rm"] == 118 and any(not CS.is_off(rm) for _, rm, _, _ in rec0["pool"])             # без ограничения пул содержит наборы с трейлингом
    assert sum(CS.is_off(rm) for _, rm, _, _ in rec0["pool"]) < len(rec["pool"])                                      # мутация: фильтр готового пула вместо ограничения сетки дал бы меньше 30 наборов


def _komb_dir(out, name, v):
    import json
    d = out / name
    d.mkdir(parents=True)
    dates = pd.to_datetime(["2022-01-03", "2022-01-04", "2023-01-09"])
    rows = [{"date": t, "strategy": s, "tf": "daily", "ticker": tk, "approach": "A", "test_year": t.year, "position": v * (1 + i), "daily_gross_return": 0.01 * v * (1 + i)}
            for s in ("S3_Donchian", "S4_Supertrend") for tk in ("A", "B") for i, t in enumerate(dates)]
    pd.DataFrame(rows).to_parquet(d / CR.OUTS[0], index=False)
    (d / "manifest.json").write_text(json.dumps({"sha256": {CR.OUTS[0]: CR.sha(d / CR.OUTS[0])}}))


def test_komb3_is_mean_of_three_distinct_variants_and_one_variant_thrice_mutation(tmp_path, monkeypatch):
    import chest_k6 as K6
    out = tmp_path / "chest"
    for n, v in zip(CL.KOMB_PARTS, (1.0, 0.0, -0.5)):
        _komb_dir(out, n, v)
    monkeypatch.setattr(CL, "OUT", out)
    monkeypatch.setattr(CL, "read_reestr", lambda path=None: pd.DataFrame({"name": ["KOMB-3"]}))
    cfg = CL.all_cfgs()["KOMB-3"]
    K6.run_mean3(cfg)
    got = pd.read_parquet(out / "KOMB-3" / CR.OUTS[0]).sort_values(["strategy", "ticker", "date"])
    one = pd.read_parquet(out / CL.KOMB_PARTS[0] / CR.OUTS[0]).sort_values(["strategy", "ticker", "date"])
    mult = np.array([1.0, 2.0, 3.0] * 4)
    assert np.allclose(got["position"].to_numpy(), (1.0 + 0.0 - 0.5) / 3 * mult) and np.allclose(got["daily_gross_return"].to_numpy(), 0.01 * (1.0 + 0.0 - 0.5) / 3 * mult)
    assert not np.allclose(got["position"].to_numpy(), one["position"].to_numpy())                                    # мутация: позиции одного варианта (OB-040) трижды — другой результат
    assert np.allclose(K6.assemble_mean([one, one, one])["position"].to_numpy(), one["position"].to_numpy()) and not np.allclose(
        K6.assemble_mean([one, one, one])["position"].to_numpy(), got["position"].to_numpy())
    import json
    man = json.loads((out / "KOMB-3" / "manifest.json").read_text())
    assert list(man["derived_from"]) == list(CL.KOMB_PARTS) and len(set(man["derived_from"].values())) == 3
    bad = []
    K6.check(bad)
    assert bad == []
    (out / CL.KOMB_PARTS[1] / CR.OUTS[0]).write_bytes((out / CL.KOMB_PARTS[0] / CR.OUTS[0]).read_bytes())          # второй источник подменён первым (тот же sha-файл, манифест прежний)
    with pytest.raises(SystemExit):
        K6.parts_frames()                                                                                              # sha источника не совпал с манифестом
    (out / CL.KOMB_PARTS[1] / "manifest.json").write_text((out / CL.KOMB_PARTS[0] / "manifest.json").read_text())      # манифест подогнан под подмену
    bad = []
    K6.check(bad)
    assert bad and any("различны" in x or "совпадают" in x or "KOMB-3" in x for x in bad)                              # три источника — не один трижды: проверка ловит
    with pytest.raises(ValueError):
        K6.assemble_mean([one])
    with pytest.raises(ValueError):
        K6.assemble_mean([one, one.iloc[:-1]])                                                                         # наборы строк не совпали


def test_krug67_summary_counters_precount_notes_and_older_texts_unchanged():
    import chest_krug as KR
    real = {1: 111.5, 2: 111.5, 3: 111.5, 4: 101.5, 5: 107.7}
    r = _reestr_all({**real, 6: 103.0, 7: 90.0})
    t6 = KR.krug_md(6, r)
    assert "Кругов подряд без улучшения лучшей меры — 2**" in t6 and "Правило остановки: продолжение" in t6 and "Следующий круг (7)" in t6 and "круг 6 не улучшил лучшую меру" in t6
    assert "Число попыток N = 74" in t6 and "Счёт: 24 + 12 + 10 + 8 + 10 + 8 + 2 = 74" in t6 and "Лучшая мера до круга 6: 101.5 %" in t6 and "реестр дописан строками № 67–74" in t6
    t7 = KR.krug_md(7, r)
    assert "Кругов подряд без улучшения лучшей меры — 0**" in t7 and "круг 7 улучшил лучшую меру" in t7 and "Число попыток N = 80" in t7 and "Счёт: 24 + 12 + 10 + 8 + 10 + 8 + 6 + 2 = 80" in t7
    t7s = KR.krug_md(7, _reestr_all({**real, 6: 103.0, 7: 104.0}))
    assert "Кругов подряд без улучшения лучшей меры — 3**" in t7s and "Правило остановки: остановка — три круга подряд без улучшения лучшей меры (круги 5, 6, 7)" in t7s and "Следующий круг" not in t7s
    assert "Кругов подряд без улучшения лучшей меры — 0**" in KR.krug_md(6, _reestr_all({**real, 6: 90.0})) and "Правило остановки: остановка — мера ≤ 5 % достигнута" in KR.krug_md(
        7, _reestr_all({**real, 6: 103.0, 7: 104.0}, {"UGOL": 4.0}))
    pre = r[r["num"] <= 66]                                                                                            # круги 6, 7 ещё не посчитаны: запись до счёта
    p7, p6 = KR.krug_md(7, pre), KR.krug_md(6, pre)
    assert "будет дописан строками № 75–80" in p7 and "ещё не посчитаны" in p7 and "trail_atr_mult = 99.0" in p7 and "dc_window = 25" in p7
    assert "будет дописан строками № 67–74" in p6 and "ещё не посчитаны" in p6 and "rank_mede" in p6 and not KR.complete(6, pre) and KR.complete(6, r)
    assert KR.krug_md(5, r) == KR.krug_md(5, pre) and "Число попыток N = 66" in KR.krug_md(5, r)                      # текст круга 5 строки кругов 6 и 7 не меняют
    mut = r.copy()
    mut.loc[mut["name"] == "OBM-100", "mera_pct"] = 1.0
    assert KR.krug_md(6, mut) != t6                                                                                    # мера круга 6 «потерялась» — текст другой


def test_expo_table_known_answers_and_mutations():
    import a_itog_lib as AI
    import chest_expo as XP
    idx = pd.bdate_range("2022-01-03", "2023-12-29")
    kr = pd.Series(0.10, index=idx)
    x = np.tile([0.01, -0.005, 0.002], len(idx) // 3 + 1)[:len(idx)]
    e = np.where(np.arange(len(idx)) % 2 == 0, 0.2, 0.6)
    cd = AI.cal_days(idx)
    c = pd.DataFrame({"exposure": e, "total_ret": x, "excess_ret": x - 0.10 / 365 * cd, "trading_ret": x}, index=idx)
    rows = XP.year_rows(c, kr, "v", "S3")
    assert [q["period"] for q in rows] == ["2022", "2023", XP.WHOLE] and [q["n_sessions"] for q in rows][2] == len(idx)
    y22 = c.index.year == 2022
    net = c["total_ret"].to_numpy() - np.maximum(0, 1 - e) * 0.10 / 365 * cd                                           # net = total − процент на свободный капитал
    assert rows[0]["exposure_pct"] == pytest.approx(e[y22].mean() * 100) and rows[2]["exposure_pct"] == pytest.approx(e.mean() * 100)
    assert rows[0]["sharpe_trading"] == pytest.approx(net[y22].mean() * np.sqrt(252) / net[y22].std(ddof=1))
    assert rows[0]["sharpe_excess"] == pytest.approx((x - 0.10 / 365 * cd)[y22].mean() * np.sqrt(252) / x[y22].std(ddof=1)) and rows[0]["sharpe_excess"] != pytest.approx(rows[0]["sharpe_trading"])
    assert rows[0]["exposure_pct"] != pytest.approx((1 - e[y22]).mean() * 100)                                         # мутация: доля свободного капитала вместо экспозиции
    t = pd.DataFrame([{"variant": v, "strategy": "S3", "period": XP.WHOLE, "n_sessions": 1, "exposure_pct": ex, "sharpe_trading": st, "sharpe_excess": se}
                      for v, ex, st, se in (("baza", 50.0, 1.0, 0.6), ("R-040", 70.0, 0.4, -0.1), ("OBM-080", 65.0, 0.5, 0.0))]
                     + [{"variant": v, "strategy": "S4", "period": XP.WHOLE, "n_sessions": 1, "exposure_pct": 1.0, "sharpe_trading": 1.0, "sharpe_excess": 1.0} for v in ("baza", "R-040", "OBM-080")])
    g = XP.gap_rows(t, "OBM-080").set_index(["strategy", "variant"])
    assert g.loc[("S3", "OBM-080"), "gap_trading"] == pytest.approx(0.5) and g.loc[("S3", "OBM-080"), "gap_excess"] == pytest.approx(0.6) and g.loc[("S3", "OBM-080"), "gap_rate"] == pytest.approx(0.1)
    assert g.loc[("S3", "R-040"), "gap_rate"] == pytest.approx(0.7 - 0.6) and len(XP.gap_rows(t, "R-040")) == 2 and len(g) == 4 and g.loc[("S4", "R-040"), "gap_rate"] == 0.0


def _ogov_series(seed=3):
    """Синтетический ряд портфеля (формат stage5c): 2022-01-03 … 2022-06-30, экспозиция 1 (net = total), ставка 0; в строке 22.02.2022 — большая доходность."""
    idx = pd.bdate_range("2022-01-03", "2022-06-30")
    x = np.random.default_rng(seed).normal(0.001, 0.01, len(idx))
    x[list(idx).index(pd.Timestamp("2022-02-22"))] = 0.26
    return pd.DataFrame({"exposure": 1.0, "total_ret": x, "excess_ret": x, "trading_ret": x}, index=idx), pd.Series(0.0, index=idx)


def test_ogov_window_and_day_known_answers_and_mutations():
    import chest_ogov as OG
    c, kr = _ogov_series()
    idx = c.index
    keep = OG.keep_outside(idx, *OG.WIN)
    want = np.array([not ("2022-02-21" <= str(d.date()) <= "2022-04-15") for d in idx])                                  # независимая запись окна, границы входят
    assert (keep == want).all() and (~keep).sum() == len(pd.bdate_range("2022-02-21", "2022-04-15"))
    x = c["total_ret"].to_numpy()
    assert OG.sharpe_kept(c, keep) == pytest.approx(x[want].mean() * np.sqrt(252) / x[want].std(ddof=1))
    half_open = ~((idx >= OG.WIN[0]) & (idx < OG.WIN[1]))                                                              # мутация: правая граница не входит в окно
    shifted = ~((idx >= OG.WIN[0] + pd.Timedelta(days=1)) & (idx <= OG.WIN[1]))                                         # мутация: окно начинается днём позже
    assert (half_open != keep).sum() == 1 and (shifted != keep).sum() == 1
    assert OG.sharpe_kept(c, half_open) != pytest.approx(OG.sharpe_kept(c, keep)) and OG.sharpe_kept(c, shifted) != pytest.approx(OG.sharpe_kept(c, keep))
    r = OG.day_row(c, kr, "v", "S3")
    d = np.asarray(idx == OG.DAY)
    assert r["day_gross_pct"] == pytest.approx(26.0) and r["day_net_pct"] == pytest.approx(26.0) and r["sum_net_pct"] == pytest.approx(x.sum() * 100)
    assert r["share_pct"] == pytest.approx(0.26 / x.sum() * 100) and r["n_window_sessions"] == (~keep).sum()
    assert r["sharpe_no_day"] == pytest.approx(x[~d].mean() * np.sqrt(252) / x[~d].std(ddof=1)) and r["sharpe_no_day"] != pytest.approx(r["sharpe_full"])
    assert r["sharpe_no_window"] == pytest.approx(OG.sharpe_kept(c, keep)) and r["sharpe_no_window"] != pytest.approx(r["sharpe_no_day"])   # окно ≠ одна строка
    with pytest.raises(SystemExit):
        OG.day_row(c.drop(OG.DAY), kr, "v", "S3")                                                                      # нет строки дня — отказ, а не молчаливый ноль


def _ogov_pos_px():
    d = pd.bdate_range("2022-01-03", "2022-01-14")                                                                     # 10 баров
    r = np.log([1.0, 1.1, 1.0, 1.2, 1.2, 0.9, 1.0, 1.1, 1.2, 1.0])                                                      # доходность бара d → d+1 у A; у B — тот же ряд ×2
    px = pd.concat([pd.DataFrame({"ticker": t, "date": d, "r": r * m}) for t, m in (("A", 1.0), ("B", 2.0))])
    p = np.array([0, 1, 1, -1, 0, 1, 1, 0, -1, -1.0])
    pos = pd.concat([pd.DataFrame({"date": d, "ticker": t, "strategy": "S3", "year": 2022, "position": p, "daily_gross_return": p * r * m}) for t, m in (("A", 1.0), ("B", 2.0))])
    return pos.reset_index(drop=True), px.reset_index(drop=True), p, r


def test_ogov_shift_one_bar_known_answer_and_peek_mutation():
    import chest_ogov as OG
    pos, px, p, r = _ogov_pos_px()
    a0 = OG.shift_bars(pos, px, 0)
    assert np.allclose(a0["daily_gross_return"], pos.sort_values(["strategy", "ticker", "date"])["daily_gross_return"])  # k = 0 — выход движка (позиция d × доходность d → d+1)
    a = OG.shift_bars(pos, px, 1)
    ga = a[a["ticker"] == "A"]
    assert np.allclose(ga["position"], np.r_[0.0, p[:-1]]) and np.allclose(ga["daily_gross_return"], np.r_[0.0, p[:-1]] * r)     # позиция d−1 × доходность d → d+1
    gb = a[a["ticker"] == "B"]
    assert np.allclose(gb["daily_gross_return"], np.r_[0.0, p[:-1]] * r * 2.0)
    peek = OG.shift_bars(pos, px, -1)                                                                                   # мутация: сдвиг в обратную сторону — заглядывание на бар вперёд
    gp = peek[peek["ticker"] == "A"]
    assert np.allclose(gp["position"], np.r_[p[1:], 0.0]) and not np.allclose(gp["daily_gross_return"], ga["daily_gross_return"])
    assert (a.groupby("ticker")["position"].first() == 0).all()                                                         # первый бар бумаги — 0
    holes = pos[~((pos["ticker"] == "A") & (pos["date"] == pd.Timestamp("2022-01-06")))]                                # у A нет бара 06.01: сдвиг — по собственным барам бумаги
    ha = OG.shift_bars(holes, px, 1)
    assert np.allclose(ha[ha["ticker"] == "A"]["position"], np.r_[0.0, np.delete(p, 3)[:-1]])


def test_ogov_always_long_missing_bar_is_zero_not_skip():
    import a_itog_lib as AI
    import chest_itog as IT
    import chest_ogov as OG
    import a_sprav_lib as AS
    kr = CL.kr_diss()
    d = kr.index[kr.index >= "2022-01-03"][:40]
    rng = np.random.default_rng(5)
    px = pd.concat([pd.DataFrame({"ticker": t, "date": d, "r": rng.normal(0.0, 0.01, len(d))}) for t in AS.TICKERS]).reset_index(drop=True)
    rows = px[~((px["ticker"] == "SBER") & (px["date"] == d[10]))]                                                      # у SBER нет бара d[10]
    pos = rows[["date", "ticker"]].assign(strategy="S3", year=2022, position=0.0, daily_gross_return=0.0).reset_index(drop=True)
    pos = pd.concat([pos, pos.assign(strategy="S4")]).reset_index(drop=True)
    ref = OG.always_long(pos, px)
    assert (ref["position"] == 1.0).all() and len(ref) == len(pos)
    c = IT.port_series(ref)["S3"][3]
    day = px[px["date"] == d[10]]
    assert c["exposure"].iloc[10] == pytest.approx(16 / 17) and c["exposure"].iloc[9] == pytest.approx(1.0)               # нет бара — позиция 0 при весе 1/17
    assert c["trading_ret"].iloc[10] == pytest.approx(day[day["ticker"] != "SBER"]["r"].sum() / 17)
    wide = ref[ref["strategy"] == "S3"].pivot(index="date", columns="ticker", values="daily_gross_return")
    assert wide.reindex(d).iloc[10].isna().sum() == 1 and wide.reindex(d).fillna(0.0).sum(axis=1).iloc[10] / 17 == pytest.approx(c["trading_ret"].iloc[10])
    skipped = wide.reindex(d).mean(axis=1).iloc[10]                                                                     # мутация: пропуск вместо нуля — вес 1/16
    assert skipped != pytest.approx(c["trading_ret"].iloc[10])
    c1 = IT.port_series(ref)["S4"][3]
    assert np.allclose(c1["trading_ret"], c["trading_ret"]) and AI.cal_days(c.index)[0] == 1.0


def test_ogov_short_shares_and_forward_returns():
    import chest_ogov as OG
    pos = pd.DataFrame({"strategy": ["S3"] * 4, "position": [-1.0, 0.0, 1.0, -0.5]})
    assert OG.short_shares(pos)["S3"] == (pytest.approx(50.0), pytest.approx(2 / 3 * 100))
    daily = pd.DataFrame({"ticker": ["A", "A", "B", "B"], "date": pd.to_datetime(["2022-01-03", "2022-01-04"] * 2), "close": [100.0, 110.0, 10.0, 5.0]})
    f = OG.forward_returns(daily).set_index(["ticker", "date"])["r"]
    assert f[("A", pd.Timestamp("2022-01-03"))] == pytest.approx(np.log(1.1)) and f[("B", pd.Timestamp("2022-01-03"))] == pytest.approx(np.log(0.5))
    assert f[("A", pd.Timestamp("2022-01-04"))] == 0.0                                                                  # последний бар бумаги — 0, не перенос на другую бумагу


def test_expo_pct_columns_gap_and_share_words_known_answers():
    import a_itog_lib as AI
    import chest_expo as XP
    import chest_itog_doc as ID
    idx = pd.bdate_range("2022-01-03", "2022-12-30")
    kr = pd.Series(0.10, index=idx)
    x = np.tile([0.01, -0.005, 0.002], len(idx) // 3 + 1)[:len(idx)]
    e = np.where(np.arange(len(idx)) % 2 == 0, 0.2, 0.6)
    cd = AI.cal_days(idx)
    c = pd.DataFrame({"exposure": e, "total_ret": x, "excess_ret": x - 0.10 / 365 * cd, "trading_ret": x}, index=idx)
    q = XP.year_rows(c, kr, "v", "S3")[-1]
    assert q["rate_deduction_pct"] == pytest.approx((e * 0.10 / 365 * cd).mean() * 252 * 100)                         # вычет = ставка на занятую долю
    assert q["rate_deduction_pct"] != pytest.approx(((1 - e) * 0.10 / 365 * cd).mean() * 252 * 100)                    # мутация: на свободную долю
    net = x - (1 - e) * 0.10 / 365 * cd
    assert q["trading_ret_pct"] == pytest.approx(net.mean() * 252 * 100)
    t = pd.DataFrame([{"variant": v, "strategy": s, "period": XP.WHOLE, "trading_ret_pct": tr, "rate_deduction_pct": dd}
                      for s in ("S3", "S4") for v, tr, dd in (("baza", 16.0, 7.0), ("R-040", 3.0, 6.5), ("OBM-080", 9.0, 9.0))])
    g = XP.gap_pct_rows(t, "OBM-080").set_index(["strategy", "variant"])
    o, f = g.loc[("S3", "OBM-080")], g.loc[("S3", "R-040")]
    assert o["gap_excess_ret"] == pytest.approx(9.0) and o["gap_trading_ret"] == pytest.approx(7.0) and o["gap_rate_ret"] == pytest.approx(2.0) and o["share_rate_pct"] == pytest.approx(200 / 9)
    assert f["gap_excess_ret"] == pytest.approx(12.5) and f["gap_rate_ret"] == pytest.approx(-0.5) and f["share_rate_pct"] == pytest.approx(-4.0)
    assert "пятой части" in ID._share_words(200 / 9) and "сужает" in ID._share_words(-4.0) and "не от ставки" in ID._share_words(5.0) and "пятой" not in ID._share_words(40.0)


def test_ogov_stop_section_compares_mera_gap_with_bootstrap_noise(tmp_path, monkeypatch):
    import chest_itog as IT
    import chest_ogov as OG
    bt = pd.DataFrame({"strategy": ["S3", "S4"], "sharpe_lo": [-0.7, -0.8], "sharpe_hi": [0.5, 0.6]})
    bt.to_csv(tmp_path / "bootstrap.csv", index=False)
    monkeypatch.setattr(IT, "DIR", tmp_path)

    def reestr(s3):
        n = ["A", "B", "C", "D", "E", "F-zap"]
        return pd.DataFrame({"name": n, "num": [1, 2, 3, 4, 5, 6], "mera_pct": [101.5, 105.1, 105.7, 105.8, 107.7, 100.0], "S3_sharpe": s3, "S4_sharpe": [0.0, 0.01, -0.02, 0.03, 0.0, 9.0]})

    txt = "\n".join(OG.sec_stop(reestr([0.01, 0.02, 0.0, -0.01, 0.0, 9.0]), None))
    assert "101.5 / 105.1 / 105.7 / 105.8 / 107.7" in txt and "F-zap" not in txt and "0.60 / 0.70" in txt and "статистически неотличим" in txt
    far = "\n".join(OG.sec_stop(reestr([0.01, 0.9, 0.0, -0.01, 0.0, 9.0]), None))                                      # мутация: соседи дальше шума бутстрапа — вывода «неотличим» быть не должно
    assert "статистически неотличим" not in far and "не меньше шума" in far


def test_krug7_note_label_80_matches_params_and_card():
    import chest_notes67 as N67
    p = pd.read_csv(CL.OUT / "OBM-080" / "params.csv")
    share = float((p["rm_trail_atr_mult"] == 99.0).mean() * 100)
    assert round(share) == 75 and "в пуле OBM-080 таких наборов уже 75 %" in N67.OTKAT_80                              # число в записи — из выбранных наборов OBM-080
    text = "\n".join(N67.NOTES[7]["interp"])
    assert N67.OTKAT_80 in text and text.startswith("**Точные значения") and "c22a4b367" in text and "числами не записаны" in text
    assert "99" not in (ROOT / "docs/plany/trend/CHEST_KARTOCHKA.md").read_text()                                       # в карточке числами не записано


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
