"""В9-SRAV: известный ответ DM на синтетике, мутант «не на пересечении ключей», отказ на строках >= 2026-03-02, пересчёт при смене строки."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.lgbm_srav import calc, readers, run, spec
from models_v2.gl3v.lgbm_srav.spec import SravError

TICKERS = [f"T{i:02d}" for i in range(17)]
YEARS = range(2017, 2026)


def dates(per_year=30):
    return [pd.Timestamp(y, 1, 1) + pd.Timedelta(days=3 * k) for y in YEARS for k in range(per_year)]


def synth(seed, k_zero=None):
    """Панель 17 бумаг × даты 2017–2025: rv случайный; f = rv·exp(шум). k_zero — число бумаг с точным прогнозом (f = rv)."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in TICKERS:
        for d in dates():
            rows.append((d, t, float(np.exp(rng.normal(-8, 0.4))), float(np.exp(rng.normal(0, 0.3)))))
    df = pd.DataFrame(rows, columns=["date", "ticker", "rv", "e"])
    df["f"] = df["rv"] * df["e"]
    return df[["date", "ticker", "rv", "f"]]


def naive_dm(L, h):
    """Независимый расчёт (циклы, без stat.core): D_t, лаг (45), Бартлетт 1/T, HLN, t Стьюдента T − 1."""
    n = L.groupby("ticker").size()
    z = (L["b"] - L["a"]) / (17 * L["ticker"].map(n))
    D = z.groupby(L["date"]).sum().sort_index().to_numpy()
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100) ** (2 / 9))
    xc = D - D.mean()
    v = sum(x * x for x in xc) / T
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * sum(xc[i] * xc[i - k] for i in range(k, T)) / T
    dm = D.mean() / math.sqrt(v / T) * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return dm, float(sps.t.sf(dm, T - 1)), float(2 * sps.t.sf(abs(dm), T - 1))


@pytest.mark.parametrize("h", [1, 5, 22])
def test_dm_known_answer_matches_independent_calc(h):
    a, b = synth(1), synth(2)
    b["rv"] = a["rv"]  # общий факт
    b["f"] = a["rv"] * np.exp(np.random.default_rng(3).normal(0.05, 0.3, len(a)))
    L = calc.pair_L([a], b)
    r = calc.window_row(L, spec.WINDOWS["full"], h)
    dm, p1, p2 = naive_dm(L, h)
    assert r["dm_hln"] == pytest.approx(dm, rel=1e-9) and r["p1"] == pytest.approx(p1, rel=1e-9) and r["p2"] == pytest.approx(p2, rel=1e-9)


def test_sign_swapped_gives_complement_and_diff_sign():
    """Перепутанный знак: LightGBM заведомо точнее (f = rv), HAR-J — с шумом → разница < 0, p1 мал; обмен ролей — p1 → 1 − p1, знак разницы обратный."""
    a = synth(4)
    a["f"] = a["rv"] * np.exp(np.random.default_rng(13).normal(0, 0.02, len(a)))
    b = synth(5)
    b["rv"] = a["rv"]
    r1 = calc.window_row(calc.pair_L([a], b), spec.WINDOWS["full"], 1)
    r2 = calc.window_row(calc.pair_L([b], a), spec.WINDOWS["full"], 1)
    assert r1["diff_pct"] < -90.0 and r2["diff_pct"] > 0.0 and r1["diff_pct"] == pytest.approx(100 * (r1["m17_lgbm"] / r1["m17_harj"] - 1))
    assert r1["p1"] < 1e-6 and r2["p1"] > 1 - 1e-6 and r1["p2"] == pytest.approx(2 * r1["p1"]) and r1["p1"] + r2["p1"] == pytest.approx(1.0)


def test_counts_of_years_and_tickers_known():
    """k = 14 бумаг с точным прогнозом: у них QLIKE LightGBM = 0 < HAR-J; у трёх остальных LightGBM хуже; M17 ряда a ниже во всех годах."""
    k = 14
    base = synth(6)
    a, b = base.copy(), base.copy()
    a["f"] = np.where(a["ticker"].isin(TICKERS[:k]), a["rv"], 2.0 * a["rv"])
    b["f"] = 1.5 * b["rv"]
    r = calc.window_row(calc.pair_L([a], b), spec.WINDOWS["full"], 1)
    assert (r["tickers_better"], r["tickers_total"], r["years_better"], r["years_total"]) == (k, 17, 9, 9)
    assert r["p1"] == 1.0 and r["p2"] == 1.0  # D_t постоянен: тест не определён, не падает


def reduced(frames, harj):
    """Мутант: сравнение «не на пересечении» — М17 каждого ряда на своих строках."""
    return (calc.own_m17([harj]), calc.own_m17(frames))


def test_intersection_mutant_is_caught():
    a, b = synth(7), synth(7)
    b["rv"] = a["rv"]
    extra = b.iloc[:3].copy()
    extra["date"] = pd.Timestamp(2030, 1, 1)  # ключей нет у LightGBM
    b = pd.concat([b, extra], ignore_index=True)
    a = a[~((a["ticker"] == "T03") & (a["date"] < pd.Timestamp(2018, 1, 1)))]  # у LightGBM нет части ключей HAR-J
    keys = calc.common_keys([a, b])
    assert len(keys) == len(a)
    L = calc.pair_L([a], b)
    assert len(L) == len(keys) and (L["date"] < pd.Timestamp(2030, 1, 1)).all()
    q = m17.m17(m17.per_ticker(L, ["a", "b"], spec.WINDOWS["full"]))
    assert q["b"] == pytest.approx(calc.own_m17([b[(b["date"] < pd.Timestamp(2030, 1, 1))].merge(a[["date", "ticker"]])]))
    own_b, _ = reduced([a], b[b["date"] < pd.Timestamp(2030, 1, 1)])
    assert abs(own_b - q["b"]) > 1e-6  # на своих строках М17 HAR-J другой: тест различает мутанта
    with pytest.raises(evalq.KeyMismatch):
        evalq.align({"a": a, "b": b})  # без пересечения строгое выравнивание отказывает


def test_fact_mismatch_stops(tmp_path):
    a, b = synth(8), synth(8)
    b["rv"] = a["rv"]
    calc.compare([a], b, 1)
    b.loc[5, "rv"] = b.loc[5, "rv"] * (1 + 1e-6)
    with pytest.raises(SravError, match="факт RV"):
        calc.compare([a], b, 1)


def test_window_without_year_refused():
    a = synth(9)
    a = a[a["date"].dt.year != 2019]
    b = a.copy()
    with pytest.raises(SravError, match="нет строк за все годы"):
        calc.window_row(calc.pair_L([a], b), spec.WINDOWS["2019"], 1)


def put(tmp_path, name, df):
    p = tmp_path / name
    df.to_parquet(p)
    return p


def test_forbidden_dates_refused(tmp_path, monkeypatch):
    """Строка 2026-03-02 не читается предикатом; если предикат не сработал — отказ; несовпадение sha — отказ до чтения."""
    d = synth(10)
    bad = pd.concat([d, pd.DataFrame([(pd.Timestamp(2026, 3, 2), "T00", 1e-4, 1e-4)], columns=d.columns)], ignore_index=True)
    p = put(tmp_path, "x.parquet", bad)
    got, _ = readers.read_checked(p, None, "x")
    assert got["date"].max() < spec.FORBIDDEN_FROM and len(got) == len(d)
    orig = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda path, **kw: orig(path, **{k: v for k, v in kw.items() if k != "filters"}))
    with pytest.raises(SravError, match="2026-03-02"):
        readers.read_checked(p, None, "x")
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("файл читался при чужом sha"))
    with pytest.raises(SravError, match="sha256"):
        readers.read_checked(p, "0" * 64, "x")
    with pytest.raises(SravError, match="2026-03-02"):
        readers.guard(bad, "g")


def write_inputs(tmp_path, f_lgbm):
    """Входы build(): ряд LightGBM (session), ряд HAR-J, списки версий, README и ITOG_SUMMARY в tmp."""
    harj = synth(11)
    lg = synth(12)
    lg["rv"] = harj["rv"]
    lg["f"] = lg["rv"] * f_lgbm
    pl, ph = put(tmp_path, "lg.parquet", lg), put(tmp_path, "harj.parquet", harj)
    (tmp_path / "v.csv").write_text(f"id,h,kl,src,series_id,path\nV1,1,KL0,session,sha256:{readers.sha256(pl)},lg.parquet\n", encoding="utf-8")
    kh = calc.own_m17([harj])
    (tmp_path / "h.csv").write_text(f"h,file,sha256,m17_readme,branch,commit\n1,harj.parquet,{readers.sha256(ph)},{kh:.9f},b,c\n", encoding="utf-8")
    (tmp_path / "s.csv").write_text(f"id,m17_full\nV1,{calc.own_m17([lg]):.9f}\n", encoding="utf-8")
    return dict(repo=tmp_path, harj_root=tmp_path, versii=tmp_path / "v.csv", summary=tmp_path / "s.csv", harj_csv=tmp_path / "h.csv")


def test_build_recomputes_on_row_change(tmp_path):
    r1 = run.build(**write_inputs(tmp_path, 1.0))
    run.refuse_if_bad(r1)
    assert len(r1["rows"]) == len(spec.ALL_WINDOWS) == 12 and r1["sverka"][0]["rows_common"] == len(synth(11))  # счёт — по таблице окон (было 3; с В14-ITOG + 2017–2021 и 8 лет)
    sub = tmp_path / "b"
    sub.mkdir()
    r2 = run.build(**write_inputs(sub, 1.3))
    assert r1["rows"][0]["m17_lgbm"] != r2["rows"][0]["m17_lgbm"] and r1["rows"][0]["m17_harj"] == r2["rows"][0]["m17_harj"]


def test_known_m17_mismatch_refused(tmp_path):
    kw = write_inputs(tmp_path, 1.0)
    (tmp_path / "s.csv").write_text("id,m17_full\nV1,0.123456789\n", encoding="utf-8")
    with pytest.raises(SravError, match="не равен известному"):
        run.refuse_if_bad(run.build(**kw))
