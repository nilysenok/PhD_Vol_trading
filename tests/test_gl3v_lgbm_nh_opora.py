"""В25-OPORA: PIT-опора новой HAR-J. Совпадение с опубликованными рядами, шесть чисел М17, отсутствие заглядывания, синтетика, подложенные ошибки, эталонный прогон движка.

Данные — панель копии (`moex_volatility/data/features/features_all.parquet`) и ряды копии HAR-J (только чтение). Сети нет. Движок HAR-J запускается только в test_etalon, отдельным процессом.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_nh import anchors as A, build as B, zapis as F, har, panel as P, pit, sverka as S

REPO = Path(__file__).resolve().parents[1]
FULL, T19 = S.FULL_YEARS, (2018, 2019)
M17_A = {1: 0.482459, 5: 0.729579, 22: 0.901400}
M17_T = {1: 0.298536, 5: 0.407206, 22: 0.462513}
M17_B = {1: 0.482583, 5: 0.730143, 22: 0.904356}
_CACHE: dict = {}


def panel() -> pd.DataFrame:
    if "p" not in _CACHE:
        _CACHE["p"] = P.read_panel()
    return _CACHE["p"]


def gen(h: int, spec=har.SPEC) -> pd.DataFrame:
    if (h, spec) not in _CACHE:
        _CACHE[(h, spec)] = B.build(panel(), h, spec)
    return _CACHE[(h, spec)]


def t19(h: int) -> pd.DataFrame:
    if ("t", h) not in _CACHE:
        _CACHE[("t", h)] = B.build_t2019(panel(), h, general=gen(h))
    return _CACHE[("t", h)]


def detect(df: pd.DataFrame, h: int, years=FULL, t: bool = False) -> dict:
    """Что ловит проверка: расхождение с рядом (ключи, tp, rv, repl, f > 1e-9) и нарушения PIT."""
    c = S.compare(df, S.published(h, t), years=years)
    off = not (c["keys"] and c["tp"] and c["rv"] and c["repl"] and c["max_rel_f"] <= 1e-9)
    return {"ryad": off, "pit": sum(pit.violations(df).values()) + len(pit.audit(df)), "cmp": c}


# ---------- (а) sha, охрана дат ----------
def test_sha_ryadov_ravny_zapiske():
    rec, now = S.zapiska_shas(), S.series_shas()
    assert len(now) == 6 and set(now) <= set(rec)
    assert all(rec[k] == v for k, v in now.items())


def test_ohrana_dat_otkaz_do_scheta():
    P.assert_limit([pd.Timestamp("2026-02-03")], "граница")  # ровно предел проходит
    for bad in ("2026-02-04", "2026-03-02", "2026-11-10"):
        with pytest.raises(P.HeldOutError):
            P.assert_limit([pd.Timestamp(bad)], "дата")
    raw = pd.DataFrame({"date": pd.to_datetime(["2026-02-03", "2026-02-04"]), "ticker": "SBER", "rv": 1.0, "close": 1.0, "jump": 0.0})
    with pytest.raises(P.HeldOutError):
        P.prepare(raw)
    assert panel()["date"].max() <= P.LIMIT and all(panel()[f"tp{h}"].max() <= P.LIMIT for h in P.HORIZONS)


def test_ohrana_panel_sha_i_dvizhok_ne_importiruetsya(tmp_path):
    other = tmp_path / "x.parquet"
    pd.DataFrame({"date": [pd.Timestamp("2020-01-01").date()], "ticker": ["SBER"], "rv": [1.0], "close": [1.0], "jump": [0.0]}).to_parquet(other)
    with pytest.raises(SystemExit):
        P.read_panel(other)
    src = "".join(f.read_text(encoding="utf-8") for f in (REPO / "models_v2/gl3v/lgbm_nh").glob("*.py"))
    assert not any(line.lstrip().startswith(("import models_v2.gl3v.harj", "from models_v2.gl3v.harj")) for line in src.splitlines())
    assert not any(m.startswith("models_v2.gl3v.harj") for m in sys.modules)


# ---------- (б) совпадение с рядами ----------
@pytest.mark.parametrize("h", [1, 5, 22])
def test_sovpadenie_full(h):
    c = detect(gen(h), h)["cmp"]
    print(f"h{h}: строк {c['n_mine']}, max rel f = {c['max_rel_f']:.3e}")
    assert c["keys"] and c["n_mine"] == c["n_pub"] == 39492
    assert c["tp"] and c["rv"] and c["repl"]
    assert c["max_rel_f"] <= 1e-9


@pytest.mark.parametrize("h", [1, 5, 22])
def test_sovpadenie_t2019(h):
    df = t19(h)
    c = detect(df, h, T19, True)["cmp"]
    print(f"h{h} T2019: строк {c['n_mine']}, max rel f = {c['max_rel_f']:.3e}")
    assert c["keys"] and c["tp"] and c["rv"] and c["repl"] and c["max_rel_f"] <= 1e-9 and c["n_mine"] == 8602
    cols = ["ticker", "date", "f", "f_nof", "repl", "n_train", "anchor"]
    a = df[df["date"] <= "2017-12-31"].reset_index(drop=True)[cols]
    b = gen(h)[lambda x: x["date"] <= "2017-12-31"].reset_index(drop=True)[cols]
    pd.testing.assert_frame_equal(a, b)  # обучающие строки прогона — те же честные якоря общего файла
    assert (df.loc[df["date"].dt.year.isin(T19), "shema"] == "T2019").all() and (df.loc[df["date"] <= "2017-12-31", "shema"] == "obshchij").all()


@pytest.mark.parametrize("h", [1, 5, 22])
def test_sovpadenie_2026_y2026(h):
    pub = pd.read_parquet(S.HARJ / f"docs/plany/harj/ITOG2/ryady_2026/HARJ_{S.ID}_Y2026_h{h}.parquet")
    pub["date"], pub["tp"] = pd.to_datetime(pub["date"]), pd.to_datetime(pub["tp"])
    c = S.compare(gen(h), pub, years=(2026,))
    assert c["keys"] and c["tp"] and c["rv"] and c["repl"] and c["max_rel_f"] <= 1e-9


@pytest.mark.parametrize("h", [1, 5, 22])
def test_sovpadenie_chasti_dvizhka_n_f_nof_up(h):
    eng = pd.read_parquet(S.ENGINE_DIR / f"K14.L6250.J5-6-8-10-12.W62.U125.h{h}.full.parquet")
    eng["date"] = pd.to_datetime(eng["date"])
    m = gen(h)[lambda x: x["date"].dt.year.isin(FULL) & x["f"].notna()].sort_values(["ticker", "date"]).reset_index(drop=True)
    e = eng.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert (m["n_train"].to_numpy() == e["n_train"].to_numpy()).all()
    assert (m["anchor"].to_numpy() == pd.to_datetime(e["anchor"]).to_numpy()).all()
    assert np.allclose(m["f_nof"], e["f_nof"], rtol=1e-9, atol=0)


# ---------- (в) М17 ----------
@pytest.mark.parametrize("h", [1, 5, 22])
def test_m17_shest_chisel_i_chtenie_b(h):
    assert round(S.m17_value(gen(h), "A", FULL), 6) == M17_A[h]
    assert round(S.m17_value(gen(h), "B", FULL), 6) == M17_B[h]
    assert round(S.m17_value(t19(h), "A", (2019,)), 6) == M17_T[h]


# ---------- (г) PIT ----------
@pytest.mark.parametrize("h", [1, 5, 22])
def test_pit_na_vseh_strokah(h):
    for df in (gen(h), t19(h)):
        assert pit.violations(df) == {"t_max_ge_date": 0, "tp_max_ge_date": 0, "t_max_pusto": 0, "tp_max_pusto": 0}
        assert pit.audit(df) == []
        has = df["f"].notna()
        assert (df.loc[has, "t_max"] < df.loc[has, "date"]).all() and (df.loc[has, "tp_max"] < df.loc[has, "date"]).all()
        assert (df.loc[~has, "prichina"] != "").all() and (df.loc[has, "prichina"] == "").all()
    g = gen(h)
    early = g[(g["rannij"] == 1) & g["f"].notna()]
    assert early["date"].min() >= pd.Timestamp("2015-10-01") and early["date"].max() < pd.Timestamp("2017-01-01") and len(early) > 5000
    assert g[g["date"] < "2015-10-01"]["f"].isna().all()  # раньше 01.10.2015 опоры нет
    assert g.loc[g["date"] >= "2017-01-01", "f"].notna().all()


def _naive_pairs(p, tk, h, anchor, kind, defect_days):
    g = p[p["ticker"] == tk].reset_index(drop=True)
    rows = []
    for i in range(21, len(g) - h):
        d, tp = g.loc[i, "date"], g.loc[i + h, "date"]
        bad = any(j <= i <= j + 21 or i == j - h for j in defect_days)
        if bad:
            continue
        if kind == "god":
            lo = pd.Timestamp(anchor.year - 7, 11, 1)
            ok = lo <= d <= pd.Timestamp(anchor.year - 2, 12, 31)
        else:
            ok = tp < anchor
        if ok:
            rows.append((d, tp))
    return rows


@pytest.mark.parametrize("tk,anchor,kind", [("SBER", "2016-04-01", "rannij"), ("IRAO", "2016-01-01", "rannij"), ("IRAO", "2017-01-01", "god"), ("LKOH", "2021-01-01", "god"), ("VTBR", "2025-01-01", "god")])
def test_pit_nezavisimyj_pereschet_obuchayushchih_par(tk, anchor, kind):
    p, h, a = panel(), 22, pd.Timestamp(anchor)
    g = p[p["ticker"] == tk].reset_index(drop=True)
    c, days = g["close"].to_numpy(), []
    days = [j for j in range(1, len(g)) if abs(np.log(c[j] / c[j - 1])) > np.log(5.0)]
    pairs = _naive_pairs(p, tk, h, a, kind, days)
    row = gen(h)[(gen(h)["ticker"] == tk) & (gen(h)["anchor"] == a) & gen(h)["f"].notna()].iloc[0]
    assert row["n_train"] == len(pairs)
    assert row["t_max"] == max(d for d, _ in pairs) and row["tp_max"] == max(t for _, t in pairs)


# ---------- (д) синтетика с известным ответом ----------
def _synth(n=1900, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-06-09", periods=n)
    rv = np.exp(rng.normal(-1.0, 0.5, n))
    rv[100] = 0.0  # rv ≤ 0 в регрессорах: подставляется последнее положительное
    return pd.DataFrame({"date": dates, "ticker": "AAA", "rv": rv, "close": 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), "jump": rng.exponential(0.05, n)})


def _naive_forecast(raw: pd.DataFrame, h: int, row: int, lam=0.625) -> float:
    """Независимая реализация циклами: якорь 2018 (обучение с 01.11.2011 до 31.12.2016), прогноз строки `row` в 2018 году."""
    rv, jp, dt = raw["rv"].to_numpy(), raw["jump"].to_numpy(), raw["date"].to_numpy()
    pos = rv.copy()
    for i in range(len(pos)):
        if pos[i] <= 0:
            pos[i] = pos[i - 1]
    x = lambda i: [pos[i] ** lam, np.mean(pos[i - 4:i + 1]) ** lam, np.mean(pos[i - 21:i + 1]) ** lam, jp[i] ** lam] + [jp[i - k] ** lam for k in (5, 6, 8, 10, 12)] + [1.0]
    tr = [i for i in range(21, len(rv) - h) if dt[i] <= np.datetime64("2016-12-31") and dt[i] >= np.datetime64("2011-11-01")]
    A_, y = np.array([x(i) for i in tr]), np.array([rv[i + h] ** lam for i in tr])
    b = np.linalg.lstsq(A_, y, rcond=None)[0]
    z = float(np.array(x(row)) @ b)
    lo, hi, mean = y.min(), y.max(), y.mean()
    z = mean if (z < lo or z > 1.25 * hi) else z
    return max(z, 0.0) ** (1 / lam)


@pytest.mark.parametrize("h", [1, 5, 22])
def test_sintetika_f_sovpadaet_s_nezavisimoj_realizaciej(h):
    raw = _synth()
    p = P.prepare(raw, limit=pd.Timestamp("2026-02-03"))
    df = B.build(p, h)
    for date in ("2018-03-05", "2018-07-17", "2018-12-27"):
        i = int(np.flatnonzero(raw["date"] == pd.Timestamp(date))[0])
        got = df.loc[df["date"] == pd.Timestamp(date), "f"].iloc[0]
        assert got == pytest.approx(_naive_forecast(raw, h, i), rel=1e-9)
    assert df.loc[df["date"] < "2015-10-01", "f"].isna().all()


def test_sintetika_tochnaya_lineynaya_svyaz_i_vklady():
    rng = np.random.default_rng(1)
    X = rng.uniform(0.2, 1.0, (400, 9))
    b_true = np.array([0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0, -0.01, 0.02, 0.4])
    with np.errstate(all="ignore"):  # шум BLAS macOS (предупреждения matmul); результат проверяется ниже
        yt = np.column_stack([X, np.ones(400)]) @ b_true
    own, te = np.arange(300), np.arange(300, 400)
    res = har.fit_predict(X, yt, own, te)
    assert res["coef"] == pytest.approx(b_true, abs=1e-9)
    assert not res["repl"].any() and res["z"] == pytest.approx(yt[te], abs=1e-9)
    assert (res["v_den"] + res["v_nedelya"] + res["v_mesyac"] + res["v_skachok"] + res["v_const"]) == pytest.approx(res["zraw"], abs=1e-12)
    assert res["v_den"] == pytest.approx(X[te, 0] * b_true[0], abs=1e-9)
    assert res["v_skachok"] == pytest.approx(X[te, 3:] @ b_true[3:9], abs=1e-9)


def test_sintetika_porog_250_par_i_granicy_filtra():
    rng = np.random.default_rng(2)
    X = rng.uniform(0.2, 1.0, (400, 9))
    yt = X.sum(axis=1)
    har.fit_predict(X, yt, np.arange(250), np.arange(250, 260))
    with pytest.raises(har.Inadmissible):
        har.fit_predict(X, yt, np.arange(249), np.arange(250, 260))
    z, repl, up = har.filt(np.array([1.0, 2.0, 2.5, 2.5000001, 0.99999, np.nan, np.inf, -np.inf]), lo=1.0, hi=2.0, mean=1.5, k_up=1.25)
    assert repl.tolist() == [False, False, False, True, True, True, True, True]  # строго выше 1,25·max и строго ниже min
    assert up.tolist() == [False, False, False, True, False, False, False, False]
    assert z[3] == 1.5 and z[2] == 2.5
    f = har.to_f(np.array([-1.0, 0.0, 1.0]))
    assert f[0] == f[1] == har.SPEC.eps and f[2] == pytest.approx(1.0)  # пол 1e-10


def test_sintetika_irao_defekt_i_rv_nol():
    raw = _synth(300)
    raw.loc[150:, "close"] = raw.loc[150:, "close"] * 107.25  # день 150 — дефектный (×107)
    p = P.prepare(raw)
    fl = P.defect_flags(p, 22, 22)
    assert fl.sum() == 23 and fl[150:172].all() and fl[128]  # окно 22 строки + строка t, чья цель — дефектный день
    X, ok = har.regressors(p)
    assert np.isfinite(X[100]).all() and ok[100]  # rv = 0 заменён последним положительным
    assert X[100, 0] == pytest.approx(raw["rv"].iloc[99] ** 0.625)
    assert not ok[:21].any() and ok[21:].all()


# ---------- (е) подложенные ошибки ----------
def test_mutant_priznaki_sdvinuty_na_stroku_vperyod():
    r = detect(B.build(panel(), 1, replace(har.SPEC, feat_shift=1)), 1)
    assert detect(gen(1), 1)["ryad"] is False and r["ryad"], r["cmp"]


def test_mutant_maska_obucheniya_do_31_12_Y_minus_1():
    r = detect(B.build(panel(), 1, replace(har.SPEC, train_end_lag=1)), 1)
    assert r["ryad"] and r["pit"] > 0, r


def test_mutant_mnozhitel_granicy_1_vmesto_1_25():
    r = detect(B.build(panel(), 1, replace(har.SPEC, k_up=1.0)), 1)
    assert r["ryad"], r["cmp"]


def test_mutant_lag_12_zamenen_na_1():
    r = detect(B.build(panel(), 1, replace(har.SPEC, lagi=(5, 6, 8, 10, 1))), 1)
    assert r["ryad"], r["cmp"]


def test_mutant_filtr_po_celi_vseh_bumag():
    r = detect(B.build(panel(), 1, replace(har.SPEC, filter_scope="all")), 1)
    assert r["ryad"], r["cmp"]


def test_mutant_koeffitsienty_t2019_na_stroke_2016_goda():
    bad = B.build_t2019(panel(), 1, honest=False)
    v, a = pit.violations(bad), pit.audit(bad)
    assert v["t_max_ge_date"] > 0 and a and detect(t19(1), 1, T19, True)["pit"] == 0
    with pytest.raises(pit.PitError):
        pit.check(bad)


def test_mutant_rannij_yakor_s_celyu_vnutri_kvartala():
    r = detect(B.build(panel(), 1, replace(har.SPEC, early_tp_inside=True)), 1)
    assert r["pit"] > 0 and r["ryad"] is False  # годовые строки целы, нарушение — только в ранних
    with pytest.raises(pit.PitError):
        pit.check(B.build(panel(), 1, replace(har.SPEC, early_tp_inside=True)))


# ---------- эталонный прогон движка, файлы ----------
def _stupeni() -> dict:
    with open(S.HARJ / "docs/plany/harj/CENTR/K14/STUPENI.csv", encoding="utf-8", newline="") as fh:
        return next(r for r in csv.DictReader(fh) if r["id"] == S.ID)


def _series_sha(df: pd.DataFrame) -> str:
    d = df.sort_values(["ticker", "date"], kind="stable")
    hh = hashlib.sha256()
    hh.update("\n".join(d["ticker"].astype(str)).encode())
    hh.update(pd.to_datetime(d["date"]).to_numpy("datetime64[ns]").tobytes())
    hh.update(np.ascontiguousarray(d["f"].to_numpy(dtype=float)).tobytes())
    hh.update(d["repl"].to_numpy(dtype=np.uint8).tobytes())
    return hh.hexdigest()


def _harj_state() -> tuple:
    st = subprocess.run(["git", "-C", str(S.HARJ), "status", "--porcelain"], capture_output=True, text=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}, check=True).stdout
    cache = subprocess.run(["find", str(S.HARJ / "models_v2"), "-name", "__pycache__"], capture_output=True, text=True, check=True).stdout
    return st, cache


def test_etalon_dvizhka_series_sha_i_f(tmp_path):
    before = _harj_state()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(S.HARJ)}
    subprocess.run([sys.executable, str(REPO / "docs/plany/lgbm/nh/opora/etalon_harj.py"), str(tmp_path)], env=env, cwd=str(REPO), check=True, capture_output=True)
    assert _harj_state() == before and before[1] == ""  # копия HAR-J не изменена, __pycache__ в ней нет
    rec = _stupeni()
    for h in (1, 5, 22):
        for t, name in ((False, f"full_h{h}"), (True, f"test2019_h{h}")):
            eng = pd.read_parquet(tmp_path / (f"ETALON_T2019_h{h}.parquet" if t else f"ETALON_h{h}.parquet"))
            eng["date"] = pd.to_datetime(eng["date"])
            assert _series_sha(eng) == rec[f"sha_{name}"]  # series_sha движка = записанная в STUPENI.csv
            mine = (t19(h) if t else gen(h))
            mine = mine[mine["date"].dt.year.isin(T19 if t else FULL) & mine["f"].notna()]
            assert _series_sha(mine) == rec[f"sha_{name}"]  # и моя — побитно, без допуска
            c = S.compare(mine, eng, years=None)
            assert c["keys"] and c["max_rel_f"] <= 1e-9


def test_zapis_dvenadtsati_failov_i_json(tmp_path):
    res = F.write_all(tmp_path, panel())
    assert len(res) == 6 and len(list(tmp_path.glob("*.parquet"))) == 6 and len(list(tmp_path.glob("*.json"))) == 6
    for h in (1, 5, 22):
        for name in (f"OPORA_h{h}", f"OPORA_T2019_h{h}"):
            m = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
            df = pd.read_parquet(tmp_path / f"{name}.parquet")
            assert m["panel_sha256"] == P.PANEL_SHA and len(m["ryady_harj_sha256"]) == 6 and m["counts"]["strok"] == len(df) and m["limit"] == "2026-02-03"
            assert m["counts"]["s_oporoj"] == int(df["f"].notna().sum())
            assert set(df.columns) == set(B.COLUMNS)
