"""Т-005, Л28: круг 8 — известные ответы на синтетике: BC (ATR Уайлдера / простое среднее / медиана, центр hl2 / медиана hl2; S·hl2 = основа), BD (квантиль по 252 ПРЕДЫДУЩИМ сессиям без текущей,
вход только при ширине не выше порога), BE (вход только по событию внутри маски отбора — позиция «уже в тренде» на момент включения не открывается), BF (подтверждение на том же закрытом баре,
x2 ⊂ x1); сетка (157 новых точек), реестр (строки 1–893 не менялись, K_t по решётке семейства), названные варианты, ворота для точек круга 8, команда `--svod`.
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): квантиль включает текущую сессию; окно квантили длиннее; вход BD при ширине выше порога; маска отбора
применяется к готовому состоянию, а не к входу (BE); подтверждение BF берёт предыдущий бар; ATR Уайлдера вместо среднего в основе S·hl2; K_t берёт соседа другого семейства; номер лучшей пары по
прежней мере; знак по повтору точки считается дважды. Тест в сеть и к данным ≥ 2022 не ходит (реестр и сохранённые ряды ворот читаются из репозитория)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_doc8 as DOC8  # noqa: E402
import cel_grid7 as G7  # noqa: E402
import cel_grid8 as G8  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run8 as R8  # noqa: E402
import cel_sel8 as S8  # noqa: E402
import cel_strat as S  # noqa: E402
import cel_strat2 as S2  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught, mkbars  # noqa: E402
from test_trend_cel3 import gate_kw  # noqa: E402

PTS = {p.name: p for p in G8.krug8()}
SHA_FIRST_894_LINES = "673dc48a48bf27cf485136bec33150550ca6affc6f0a9cadff9a7d33161d3720"          # sha256 заголовка и строк 1–893 реестра в коммите 6b872b4db


def walk(n=500, seed=3, drift=0.0006):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(drift, 0.012, n)))
    return mkbars(c, h=c * 1.008, l=c * 0.992)


# ───────────── BC ─────────────
def tr_bars(tr, hl2=None):
    """Бары с известным истинным диапазоном: закрытие постоянно (100) либо равно hl2, high/low = hl2 ± tr/2."""
    tr = np.asarray(tr, float)
    mid = np.full(len(tr), 100.0) if hl2 is None else np.asarray(hl2, float)
    return mkbars(mid, h=mid + tr / 2, l=mid - tr / 2)


def test_atr_kinds_known_answers_wilder_mean_median():
    b = tr_bars([3, 3, 3, 12, 12])
    w, s, m = (S8.atr_of(b, 3, k) for k in "WSM")
    assert w[2] == s[2] == m[2] == 3.0 and np.isnan(w[1]) and np.isnan(s[1]) and np.isnan(m[1])
    assert (w[3], s[3], m[3]) == (6.0, 6.0, 3.0)                                       # Уайлдер: (3·2 + 12)/3; среднее (3+3+12)/3; медиана {3,3,12}
    assert (w[4], s[4], m[4]) == (8.0, 9.0, 12.0)                                      # Уайлдер (6·2 + 12)/3; среднее (3+12+12)/3; медиана {3,12,12}


def test_center_known_answer_hl2_and_rolling_median_of_hl2():
    hl2 = [1, 5, 2, 8, 3]
    b = tr_bars([2] * 5, hl2)
    assert list(S8.center_of(b, 3, "hl2")) == [float(x) for x in hl2]
    assert list(S8.center_of(b, 3, "med")[2:]) == [2.0, 5.0, 3.0] and np.isnan(S8.center_of(b, 3, "med")[1])


def check_s_hl2_is_base(st_fn):
    b = walk()
    assert np.array_equal(st_fn(b, 20, 3), S.supertrend_dir(b.h, b.l, b.c, 20, 3))      # S·hl2 — точка основы: реестр кругов 4 и 6 остаётся верным


def test_supertrend_s_hl2_equals_base_and_other_atr_or_center_differ():
    check_s_hl2_is_base(lambda b, p, m: S8.st_dir(b, p, m, "S", "hl2"))
    assert caught(check_s_hl2_is_base, lambda b, p, m: S8.st_dir(b, p, m, "W", "hl2"))     # мутант: ATR Уайлдера вместо среднего в основе
    b = walk()
    base = S.supertrend_dir(b.h, b.l, b.c, 20, 3)
    assert all((S8.st_dir(b, 20, 3, a, c) != base).any() for a, c in (("M", "hl2"), ("W", "med"), ("S", "med"), ("M", "med")))


# ───────────── BD ─────────────
def check_quantiles(fn):
    v = np.array([0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5])
    didx = np.repeat(np.arange(5), 2)
    got = fn(v, didx)[0]
    exp = np.array([np.nan] * 4 + [.75, .75, 1.75, 1.75, 2.75, 2.75])               # медиана двух ПРЕДЫДУЩИХ сессий; сессии 0–1 — меньше min_hist = 2
    assert np.allclose(got, exp, equal_nan=True)


def test_session_quantiles_use_only_previous_sessions_in_window():
    check_quantiles(lambda v, d: S8.session_quantiles(v, d, [0.5], window=2, min_hist=2))
    assert caught(check_quantiles, lambda v, d: S8.session_quantiles(v, d, [0.5], window=2, min_hist=2, include_current=True))    # мутант: текущая сессия в окне
    assert caught(check_quantiles, lambda v, d: S8.session_quantiles(v, d, [0.5], window=3, min_hist=2))                          # мутант: окно длиннее
    q = S8.session_quantiles(np.array([1.0, np.nan, 3.0, 5.0]), np.array([0, 0, 1, 1]), [0.5, 1.0], window=5, min_hist=1)         # NaN пропускаются; две квантили
    assert q.shape == (2, 4) and np.isnan(q[:, :2]).all() and list(q[:, 2]) == [1.0, 1.0]


def test_width_ratio_known_answer_channel_before_bar_over_previous_close():
    b = mkbars([9, 11, 10, 12, 11], h=[10, 12, 11, 13, 12], l=[8, 9, 9, 10, 10])
    w = S8.width_ratio(b, 2)
    assert np.isnan(w[:2]).all() and w[2] == pytest.approx((12 - 8) / 11) and w[3] == pytest.approx((12 - 9) / 10)


def entries(state):
    return np.flatnonzero((state > 0) & (np.r_[0.0, state[:-1]] == 0))


def test_bd_s3_enters_only_when_channel_not_wider_than_threshold():
    b = walk()
    wr = S8.width_ratio(b, 20)
    with np.errstate(invalid="ignore"):
        base = S2.run_engine(b.c > S.prev_max(b.h, 20), ~(b.c < S.prev_min(b.l, 20)), b.c)
    assert np.array_equal(S8.state_bd_s3(b, 20, 20, 0.5, thr=np.full(len(b.c), np.inf)), base)      # порог не ограничивает — основа
    assert not S8.state_bd_s3(b, 20, 20, 0.5, thr=np.full(len(b.c), -1.0)).any()                   # порог ниже любой ширины — входов нет
    thr = np.full(len(b.c), np.median(wr[entries(base)]))                                           # половина входов основы — при более узком канале, чем порог

    def check(fn):
        st = fn(thr)
        e = entries(st)
        assert len(e) > 0 and (wr[e] <= thr[e]).all() and st.sum() < base.sum()

    check(lambda t: S8.state_bd_s3(b, 20, 20, 0.5, thr=t))
    with np.errstate(invalid="ignore"):
        mut = lambda t: S2.run_engine((b.c > S.prev_max(b.h, 20)) & (wr >= t), ~(b.c < S.prev_min(b.l, 20)), b.c)  # noqa: E731
    assert caught(check, mut)                                                                       # мутант: вход при ширине выше порога


def test_bd_s4_accepts_flip_only_by_threshold_and_holds_while_direction_up():
    b = walk(seed=5)
    d = S.supertrend_dir(b.h, b.l, b.c, 20, 3)
    up = d > 0
    assert not S8.state_bd_s4(b, 20, 3, 0.5, thr=np.full(len(b.c), -1.0)).any()
    full = S8.state_bd_s4(b, 20, 3, 0.5, thr=np.full(len(b.c), np.inf))
    first = int(np.flatnonzero(up & ~np.r_[False, up[:-1]])[0])
    assert (full[first:] == up[first:]).all() and (full <= up).all()
    ratio = S8.atr_of(b, 20, "S") / b.c
    half = S8.state_bd_s4(b, 20, 3, 0.5, thr=np.full(len(b.c), np.nanmedian(ratio)))
    assert (half <= full).all() and half.sum() < full.sum()


# ───────────── BE ─────────────
def test_event_run_known_answer_and_entry_requires_event_inside_mask():
    ent = np.array([0, 1, 0, 0, 1, 0, 1, 0], bool)
    hold = np.array([1, 1, 1, 0, 1, 1, 1, 1], bool)
    mask = np.array([1, 1, 1, 1, 1, 0, 1, 1], bool)
    assert list(S8._event_run(ent, hold, mask)) == [0, 1, 1, 0, 1, 0, 1, 1]                        # вне отбора забывает позицию; после выхода входа на том же баре нет

    def check(fn):
        e, h = np.array([1, 0, 0, 0], bool), np.ones(4, bool)
        assert not fn(e, h, np.array([0, 1, 1, 1], bool)).any()                                      # событие до включения в отбор — позицию «уже в тренде» не открывает
        assert list(fn(np.array([1, 0, 1, 0], bool), h, np.array([0, 1, 1, 1], bool))) == [0, 0, 1, 1]

    check(S8._event_run)
    assert caught(check, lambda e, h, m: S8._event_run(e, h, np.ones(len(e), bool)) * m)             # мутант: маска применяется к готовому состоянию


def test_state_be_s3_is_donchian_events_inside_mask_only():
    b = walk()
    mask = np.zeros(len(b.c), bool)
    mask[100:300] = True
    st = S8.state_be(b, "S3", 20, 1, mask)
    assert not st[~mask].any() and entries(st).size > 0
    with np.errstate(invalid="ignore"):
        brk = b.c > S.prev_max(b.h, 20)
    assert brk[entries(st)].all()                                                                    # каждый вход — на баре события
    up = S.supertrend_dir(b.h, b.l, b.c, 20, 3) > 0
    st4 = S8.state_be(b, "S4", 20, 3, mask)
    assert not st4[~mask].any() and (st4 <= up).all() and (up & ~np.r_[False, up[:-1]])[entries(st4)].all()


# ───────────── BF ─────────────
def test_bf_s3_confirms_on_same_bar_and_x2_exits_no_later_than_x1():
    c = np.r_[np.full(30, 100.0), 101.0, np.linspace(101, 125, 12), np.full(10, 125.0)]               # пробой на 30-м баре, Supertrend подтверждает с 33-го
    b = mkbars(c, h=c * 1.008, l=c * 0.992)
    up = S.supertrend_dir(b.h, b.l, b.c, 5, 3) > 0
    with np.errstate(invalid="ignore"):
        brk = b.c > S.prev_max(b.h, 20)
    assert np.flatnonzero(brk)[0] == 30 and np.flatnonzero(up)[0] == 33

    def check(fn):
        assert list(entries(fn(1))) == [33]                                                           # вход — на первом баре, где пробой и подтверждение вместе (не раньше и не позже)

    check(lambda x: S8.state_bf_s3(b, 20, 20, 5, 3, x))
    with np.errstate(invalid="ignore"):
        mut = lambda x: S2.run_engine(brk & np.r_[False, up[:-1]], ~(b.c < S.prev_min(b.l, 20)), b.c)  # noqa: E731
    assert caught(check, mut)                                                                        # мутант: подтверждение с прошлого бара
    w = walk(drift=0.0003)
    x1, x2 = (S8.state_bf_s3(w, 20, 20, 10, 2, x) for x in (1, 2))
    assert (x2 <= x1).all() and x2.sum() < x1.sum() and not S8.state_bf_s3(w, 20, 20, 10, 1e9, 1).any()   # x2 ⊂ x1; недостижимая подтверждающая основа — входов нет


def test_bf_s4_enters_above_channel_middle_and_x2_is_inside_x1():
    b = walk(drift=0.0003)
    up = S.supertrend_dir(b.h, b.l, b.c, 20, 3) > 0
    mid = (S.prev_max(b.h, 10) + S.prev_min(b.l, 10)) / 2.0
    x1, x2 = (S8.state_bf_s4(b, 20, 3, 10, x) for x in (1, 2))
    assert (x1 <= up).all() and (x2 <= x1).all() and x2.sum() < x1.sum()
    assert (b.c[entries(x1)] > mid[entries(x1)]).all() and entries(x1).size > 0


# ───────────── сетка и реестр ─────────────
def test_grid8_counts_names_and_neighbours_stay_inside_family_and_strategy():
    pts = G8.krug8()
    fam = {f: sum(p.fam == f for p in pts) for f in G8.FAMILY_RU8}
    assert len(pts) == 157 and fam == {"BA": 32, "BB": 32, "BC": 33, "BD": 16, "BE": 12, "BF": 32} and len({p.name for p in pts}) == 157
    assert sum(len(G8.family_nodes(f)) for f in G8.FAMILY_RU8) == 188
    assert not {p.name for p in pts} & set(G7.all_by_name7())                                       # новые точки — только те, которых нет в кругах 1–7
    allp = G8.all_by_name8()
    for p in pts:
        assert p.o("top") in (0, 2, 3, 4, 5, 6, 7, 8) and p.strat == p.name[:2]
        for q in G8.fam_neighbours(p.fam, p.name):
            assert q in allp and allp[q].strat == p.strat and (q in G8.family_nodes(p.fam) or q == p.base)           # BD: «выключено» — основа
    bd = [p for p in pts if p.fam == "BD"]
    assert {p.q for p in bd} == {0.25, 0.5} and {p.o("top") for p in bd} == {0, 3}


def test_reestr_first_893_rows_unchanged_and_circle8_rows_appended():
    raw = (R.REESTR).read_bytes().split(b"\n")
    assert raw[0].endswith(b",ret_k,tpy_k,mera_k,K_k")                                              # Т-006 дописал справа четыре столбца
    old = [ln.rsplit(b",", 4)[0] for ln in raw[:894]]                                               # прежние поля: без последних четырёх
    assert hashlib.sha256(b"\n".join(old) + b"\n").hexdigest() == SHA_FIRST_894_LINES               # заголовок + строки 1–893 равны коммиту 6b872b4db
    df = R.read_reestr(last_krug=None)
    d8 = df[df["krug"] == 8]
    assert len(R.read_reestr()) == 893 and len(df) == 1050 and list(d8["num"]) == list(range(894, 1051))
    assert list(d8["name"]) == [p.name for p in G8.krug8()] and set(d8["fam"]) == set(G8.FAMILY_RU8)
    assert (df.loc[df["krug"] < 8, "num"].values == np.arange(1, 894)).all() and df["name"].is_unique


def check_kt(neighbours):
    df = R.read_reestr(last_krug=None)
    mera = dict(zip(df["name"], df["mera_t"]))
    d8 = df[df["krug"] == 8]
    for r in d8.itertuples():
        assert r.K_t == pytest.approx(np.mean([mera[r.name]] + [mera[x] for x in neighbours(r.name)]), abs=1e-9)
        assert r.admitted == bool(r.sharpe_h1 > 0 and r.sharpe_h2 > 0 and r.sharpe_next >= 0.5 * r.sharpe)


def test_k_t_is_mean_over_point_and_family_neighbours_and_admission_rule():
    check_kt(G8.neighbours_names)
    other = G8.family_nodes("BF")[0]
    assert caught(check_kt, lambda n: G8.neighbours_names(n) + [other])                             # мутант: сосед другого семейства


def test_named_candidates_follow_new_order_and_skip_opened_pairs():
    df = R.read_reestr(last_krug=None)
    opened = DOC8.opened8()
    assert len(opened) == 18 and V.OPENED_BEFORE[8] == 17 and opened[-1] == DOC8.OPEN7[0]
    nm, notes = DOC8.select8(df, opened)
    assert list(nm)[0] == DOC8.ROLE_MAIN and not set(nm.values()) & set(map(tuple, opened)) and len(set(nm.values())) == len(nm)
    adm = df.set_index("name")["admitted"]
    assert all(adm[n] for pair in nm.values() for n in pair) and set(notes) == set(G8.FAMILY_RU8)
    top = DOC8.ranked(df, "S3")
    assert top["K_t"].is_monotonic_increasing and top["admitted"].all()


# ───────────── ворота ─────────────
@pytest.mark.parametrize("p3_,p4_", [("S3-H1-N100-MN-L-f0+cfyx2+lm63top3wNu", "S4-H4-p40-m3-L-f0+atrMmed+lm63top2wNu"),
                                    ("S3-H1-N50-MN-L-f0+ev63top2wNu", "S4-H1-p200-m4-L-f0+sq50+lm63top3wNu")])
def test_gate_opens_circle8_pair_on_synthetic_and_writes_dd_port_and_wr_t(tmp_path, p3_, p4_):
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n06.12.2026,{p3_},{p4_},P-1\n", encoding="utf-8")
    row = V.open_pair(p3_, p4_, **gate_kw(tmp_path))
    assert list(V.read_rows(tmp_path / "vorota.csv")[0]) == V.VCOLS and row["num"] == 1                                # формат vorota.csv не менялся
    q = pd.read_parquet(tmp_path / "vorota" / "1" / f"{p3_}.parquet")
    assert q["date"].min() >= pd.Timestamp("2022-01-03") and q["pos"].abs().max() <= 17.0 + 1e-9
    dop = V.read_rows(tmp_path / V.DOP_NAME)
    assert len(dop) == 1 and dop[0]["S3_dd_port"] != "" and dop[0]["S4_dd_port"] != "" and dop[0]["S3_wr_t"] != "" and dop[0]["planka_t"] != ""
    assert float(dop[0]["mera_pair_t"]) == max(float(dop[0]["S3_mera_t"]), float(dop[0]["S4_mera_t"]))
    with pytest.raises(SystemExit):
        V.open_pair(p3_, p4_, **gate_kw(tmp_path))                                                                      # повторное открытие — отказ
    with pytest.raises(SystemExit):
        V.open_pair(p3_.replace("top3", "top9"), p4_, **gate_kw(tmp_path))                                              # нет такой точки


def test_dop_point_covers_circle8_and_not_old_unweighted_points():
    assert V.dop_point(PTS["S3-H1-N100-MN-L-f0+cfyx2+lm63top3wNu"]) and V.dop_point(PTS["S4-H1-p200-m4-L-f0+sq50"])
    assert not V.dop_point(G8.all_by_name8()["S3-D-N20-MN-L-f0"])
    assert D.last_day("razrabotka") == pd.Timestamp("2021-12-30") and R.WIN["full"][1] == pd.Timestamp("2021-12-30")


# ───────────── --svod ─────────────
def vrow(num, s3, s4, sh3, sh4, mp, lag=(0.5, 0.4, 0.2, 0.05)):
    r = {"num": str(num), "time": "t", "s3": s3, "s4": s4, "mera_pair": str(mp), "planka": "0"}
    for s, sh in (("S3", sh3), ("S4", sh4)):
        r.update({f"{s}_sharpe": str(sh), f"{s}_ret": "0.1", f"{s}_expo": "50.0", f"{s}_tpy": "9.5", f"{s}_dd": "-12.0", f"{s}_wr": "49.0",
                  f"{s}_lag_sharpe": str(lag[0]), f"{s}_lag_ret": str(lag[1]), f"{s}_lag_dd": str(lag[2]), f"{s}_lag_wr": str(lag[3])})
    return r


def test_svod_block_width_names_and_corrected_numbers():
    r = vrow(10, "S3-H1-N100-MN-L-f0+cfyx2+lm63top3wNu", "S4-H4-p40-m3-L-f0+atrMmed+lm63top2wNu", -12.345, 0.5, 1.2345)
    r["S3_ret"], r["S3_dd"], r["S3_tpy"] = "123.456", "-100.0", "123.4"
    assert max(len(x) for x in SV.open_block(r, None)) <= SV.WIDTH
    long = dict(r, s3="S3-" + "x" * 52, s4="S4-" + "y" * 52)                                               # строка «№ стр имя» шире 60 знаков — имя на отдельной строке
    assert max(len(x) for x in SV.names_lines([long])) <= SV.WIDTH and len(SV.names_lines([long])) == 4 and len(SV.names_lines([r])) == 2
    dop = {"S3_wr_t": "51.5", "S3_lag_wr_t": "0.01", "S4_wr_t": "52.5", "S4_lag_wr_t": "0.02", "mera_pair_t": "0.8", "planka_t": "1"}
    vals, mp, pl = SV.pair_values(r, dop)
    assert vals["S3"]["wr_t"] == 51.5 and vals["S3"]["lag"][3] == 0.01 and (mp, pl) == (0.8, 1)
    vals, mp, pl = SV.pair_values(r, None)
    assert vals["S3"]["wr_t"] == 49.0 and mp == 1.2345 and pl == 0                                          # нет строки — прежние числа


def test_svod_best_pair_uses_corrected_measure():
    rows = [vrow(1, "a", "b", 0.1, 0.1, 0.5), vrow(2, "c", "d", 0.1, 0.1, 0.7)]
    dops = {"1": {"mera_pair_t": "0.9"}}

    def check(best):
        assert best(rows, dops) == 2

    check(SV.best_num)
    assert caught(check, lambda rs, ds: min((float(r["mera_pair"]), int(r["num"])) for r in rs)[1])      # мутант: прежняя мера без поправки wr_t
    assert SV.best_num([vrow(5, "a", "b", 0, 0, 0.4), vrow(3, "c", "d", 0, 0, 0.4)], {}) == 3             # равенство — раньше


def test_svod_attempts_table_known_answer():
    reestr = pd.DataFrame({"name": list("abcde"), "krug": [1, 1, 1, 2, 2]})
    lines, att = SV.attempts_table(reestr, 3)
    assert att == 5 + SV.T003 and any("попыток 85 (реестр 5 + 80), открытий 3" in x for x in lines) and any("попытки + открытия = 88" in x for x in lines)


def check_sign(fn):
    reestr = pd.DataFrame({"name": ["a", "b", "c", "d"], "sharpe": [0.4, 0.3, -0.2, 0.6]})
    rows = [vrow(1, "a", "c", 0.1, -0.1, 0), vrow(2, "b", "c", -0.1, -0.3, 0), vrow(3, "a", "d", 0.2, -0.4, 0)]
    cnt, bad = fn(reestr, rows)
    assert cnt["S3"] == (1, 2) and cnt["S4"] == (1, 2) and cnt["вместе"] == (2, 4) and cnt["пары (обе)"] == (1, 3) and bad == ["b", "d"]


def test_svod_sign_share_counts_distinct_points_once():
    check_sign(SV.sign_rows)

    def mutant(reestr, rows):                                                                                  # мутант: повтор точки считается заново
        dev = dict(zip(reestr["name"], reestr["sharpe"]))
        ok = {s: [SV.sign(dev[r[s.lower()]]) == SV.sign(float(r[f"{s}_sharpe"])) for r in rows] for s in SV.STRATS}
        cnt = {s: (sum(v), len(v)) for s, v in ok.items()}
        return {**cnt, "вместе": (sum(cnt["S3"][:1]) + cnt["S4"][0], 6), "пары (обе)": (1, 3)}, ["b", "d"]

    assert caught(check_sign, mutant)


def test_svod_dsr_uses_open_count_and_attempts_plus_open(monkeypatch):
    rng = np.random.default_rng(1)
    ex = rng.normal(0.0006, 0.01, 1089)
    ps = {"ex": ex, "tot": ex + 0.0003, "net": ex, "dates": pd.bdate_range("2015-01-05", periods=1089)}
    monkeypatch.setattr(SV.L, "port_series", lambda *a, **k: ps)
    monkeypatch.setattr(SV.M, "rows_of", lambda *a, **k: None)
    rows = [vrow(i, f"s3-{i}", f"s4-{i}", 0.1 * i, 0.2 - 0.05 * i, 1.0 - 0.1 * i) for i in range(1, 5)]
    num, out = SV.dsr_rows(rows, {}, lambda row: {"S3": (None, None), "S4": (None, None)}, None, 100)
    assert num == 4 and [(s, n) for s, n, _ in out] == [("S3", 4), ("S3", 104), ("S4", 4), ("S4", 104)]
    for i in (0, 2):
        assert out[i][2]["dsr"] > out[i + 1][2]["dsr"] and out[i][2]["sr0"] < out[i + 1][2]["sr0"]          # больше проб — выше планка, ниже DSR


N_OPEN_KNOWN = 17                  # известный ответ сводки снят при 17 открытиях и реестре кругов 1–8 (1050 строк); `vorota*.csv` и реестр только дополняются


def svod_on_first(monkeypatch, path, n_open, last_krug):
    """`SV.cmd_svod` на срезе: первые n_open строк `vorota.csv` и `vorota_dop.csv`, реестр кругов ≤ last_krug (файлы не копируются, подменяются только читалки)."""
    read_rows, read_dop, read_reestr = V.read_rows, V.read_dop, R.read_reestr
    monkeypatch.setattr(V, "read_rows", lambda p: read_rows(p)[:n_open])
    monkeypatch.setattr(V, "read_dop", lambda p: (lambda head, rows: (head, rows[:n_open]))(*read_dop(p)))
    monkeypatch.setattr(R, "read_reestr", lambda *a, **k: read_reestr(last_krug=last_krug))
    nums = SV.cmd_svod(path)
    return nums, path.read_text(encoding="utf-8")


def check_known_17(nums, text):
    assert nums["best"] == 13 and nums["open"] == N_OPEN_KNOWN and "мера пары 80.0 %" in text and "открытие 13" in text
    assert max(len(x) for x in SV.fenced_lines(text)) <= SV.WIDTH
    assert [d["N"] for _, _, d in nums["dsr"]] == [17, 1147, 17, 1147] and nums["attempts"] == 1130 and nums["sign"]["вместе"][1] == 31


def test_cmd_svod_on_saved_rows_known_best_pair_and_width(tmp_path, monkeypatch):
    with monkeypatch.context() as m:                                                                           # известный ответ — на первых 17 открытиях
        nums, text = svod_on_first(m, tmp_path / "CEL_SVOD_17.md", N_OPEN_KNOWN, 8)
    check_known_17(nums, text)
    with monkeypatch.context() as m:                                                                           # мутант: 18 открытий вместо 17 — проверка падает
        nums18, text18 = svod_on_first(m, tmp_path / "CEL_SVOD_18.md", N_OPEN_KNOWN + 1, 8)
    assert nums18["open"] == 18 and caught(check_known_17, nums18, text18)
    path = tmp_path / "CEL_SVOD.md"                                                                            # полный файл: число открытий = числу строк, ширина таблиц
    nums_all = SV.cmd_svod(path)
    assert nums_all["open"] == len(V.read_rows(V.VOROTA)) >= N_OPEN_KNOWN
    assert max(len(x) for x in SV.fenced_lines(path.read_text(encoding="utf-8"))) <= SV.WIDTH


def test_svod_reads_no_gate_bars_and_does_not_call_gate():
    src = Path(SV.__file__).read_text(encoding="utf-8").split('"""', 2)[2]                              # код без docstring
    assert "D.gate" not in src and "build_market" not in src and "open_pair" not in src and "eval_pair" not in src      # чтение только сохранённых файлов
    assert R8.N_BEFORE == 893
