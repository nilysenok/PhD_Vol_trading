"""xgbtik st16 (круг 7, лист Л2): ячейки слоёв Т19п / Т19с / Т19сп — «будущее не влияет» (RV панели и пары после даты t не меняют слой даты t), слой по ряду своей формы,
ключ кэша (смена любого входа / параметра слоя — промах), вложение на готовых ячейках dev (только якорь 2017, t⁺ ≤ 31.12.2021); мутант: якорь со сдвигом +1 день."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401  (фикстура: формы и обёртки ocenka возвращаются как были)

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, ocenka, st16_cell as C, st16_layers as L, st16_stages as S, store

NT, ND, T0 = 14, 800, 650  # бумаг, дней, номер даты t0 в проверке «будущее не влияет»


def world(seed: int = 5):
    """Панель RV (NT бумаг, ND дней) и строки пула: дата d, цель на d + 22 сессии бумаги, факт — RV панели в t⁺; две формы ряда: f1 — занижен (активирует слои), f2 — завышен."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-06-09", periods=ND)
    tick = [f"T{i:02d}" for i in range(NT)]
    P = pd.DataFrame({"date": np.repeat(dates, NT), "ticker": np.tile(tick, ND), "rv": np.exp(rng.normal(-8, 0.5, ND * NT))})
    P = P.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker", sort=False)
    P["tdate"], P["y"] = g["date"].shift(-22), g["rv"].shift(-22)
    K = P.dropna().rename(columns={"rv": "rv0", "y": "rv"})[["ticker", "date", "tdate", "rv"]].reset_index(drop=True)
    f1 = K["rv"].to_numpy() * np.exp(rng.normal(-1.0, 0.3, len(K)))
    return P[["date", "ticker", "rv"]], K, {"a": f1, "b": f1 * 20.0}


def test_future_does_not_change_past_layers():
    """Изменение RV панели, фактов пар и прогнозов формы после даты t0 не меняет слои дат ≤ t0 (побитно)."""
    P, K, F = world()
    t0 = pd.bdate_range("2014-06-09", periods=ND)[T0]
    base = C.apply_layers(K, F, P)
    P2 = P.copy()
    P2.loc[P2["date"] > t0, "rv"] *= 7
    K2 = K.copy()
    K2.loc[K2["tdate"] > t0, "rv"] *= 7
    F2 = {n: np.where(K["date"] > t0, f * 3, f) for n, f in F.items()}
    new = C.apply_layers(K2, F2, P2)
    m = (K["date"] <= t0).to_numpy()
    assert m.sum() > 1000 and (~m).sum() > 1000
    for n in F:
        for k in ("S1", "S2", "S3", "k1", "w2", "k3"):
            assert np.array_equal(base[n][k][m], new[n][k][m]), (n, k)
    assert any(not np.array_equal(base["a"][k][~m], new["a"][k][~m]) for k in ("S1", "S2", "S3"))  # а после t0 слой меняется — проверка не пустая
    assert (base["a"]["k1"][m] > 0).any() and (base["a"]["w2"][m] > 0).any()  # слои на предпосылке действительно включены


def test_mutant_anchor_shifted_plus_one_day_is_caught(monkeypatch):
    """Мутант: якорь строки берёт значение следующего дня панели — слой даты t0 начинает зависеть от RV после t0."""
    P, K, F = world()
    t0 = pd.bdate_range("2014-06-09", periods=ND)[T0]
    roll0 = L.roll_anchors

    def bad(Pn):
        A = roll0(Pn)
        for c in ("am", "ag"):
            A[c] = A.groupby("ticker", sort=False)[c].shift(-1)
        return A

    monkeypatch.setattr(C.L, "roll_anchors", bad)
    P2 = P.copy()
    P2.loc[P2["date"] > t0, "rv"] *= 7
    a, b = C.apply_layers(K, F, P), C.apply_layers(K, F, P2)
    m = (K["date"] <= t0).to_numpy()
    assert any(not np.array_equal(a["a"][k][m], b["a"][k][m]) for k in ("S1", "S2", "S3"))  # на этом мутанте инвариантность из теста выше нарушена


def test_layer_is_fit_on_own_form_series():
    """Параметры PIT — по ряду своей формы: у занижённой и завышенной форм они различаются; пол на завышенной форме не включается."""
    P, K, F = world()
    r = C.apply_layers(K, F, P)
    assert r["a"]["k1"].mean() > r["b"]["k1"].mean() + 0.2
    assert np.array_equal(r["b"]["S1"][r["b"]["k1"] == 0], F["b"][r["b"]["k1"] == 0])


def test_pick_and_stage_frame_columns(forms11):  # forms11: register() и формы возвращаются как были (раньше S.register() здесь протекал в st2_setka / st3_t2p)
    P, K, F = world()
    res = C.apply_layers(K, F, P)
    for stage, (pa, pb) in {"T19p": ("k1", None), "T19s": ("w2", None), "T19sp": ("w2", "k3")}.items():
        f, a, b = C.pick(res["a"], stage)
        assert np.array_equal(f, res["a"][{"T19p": "S1", "T19s": "S2", "T19sp": "S3"}[stage]]) and np.array_equal(a, res["a"][pa])
        assert (np.isnan(b).all() if pb is None else np.array_equal(b, res["a"][pb]))
    out = C.stage_frame(K, res, "T19sp")
    assert list(out.columns) == C.KEYS + [f"{p}_{n}" for n in F for p in ("f", "pa", "pb")]


def fake_source(root, years, stage=S.SRC, salt=""):
    for y in years:
        for t in data.TICKERS:
            pq, js = store.paths(stage, t, S.H, y, root)
            pq.parent.mkdir(parents=True, exist_ok=True)
            js.write_text(json.dumps({"key": f"{salt}{stage}{t}{y}"}))
            pq.write_bytes(b"x")


def test_cache_key_misses_on_any_input_change(tmp_path, monkeypatch):
    root = tmp_path
    fake_source(root, (2017, 2018))
    ctx = {"matrix": "m1", "code": "c1", "forms": ("exp", "T2a")}
    k = S.key(ctx, "T19p", "SBER", 2018, root)
    assert k == S.key(dict(ctx), "T19p", "SBER", 2018, root)
    assert k != S.key({**ctx, "matrix": "m2"}, "T19p", "SBER", 2018, root)  # другая матрица
    assert k != S.key({**ctx, "code": "c2"}, "T19p", "SBER", 2018, root)  # другой код
    assert k != S.key({**ctx, "forms": ("exp",)}, "T19p", "SBER", 2018, root)  # другой список форм
    assert k != S.key(ctx, "T19s", "SBER", 2018, root) and k != S.key(ctx, "T19p", "GAZP", 2018, root) and k != S.key(ctx, "T19p", "SBER", 2017, root)
    fake_source(root, (2017, 2018), stage=S.SRC0)
    assert k != S.key(ctx, "T19p_0", "SBER", 2018, root)  # справка на другой опоре — другой ключ
    for name, val in (("GK", (0.0, 1.0)), ("GW", (0.0, 0.5, 1.0)), ("MINP", 61), ("MINB", 13), ("WIN_M", 250), ("WIN_G", 500)):  # любой параметр слоя
        monkeypatch.setattr(S, name, val)
        assert k != S.key(ctx, "T19p", "SBER", 2018, root), name
        monkeypatch.undo()
    pq, js = store.paths(S.SRC, "SBER", S.H, 2017, root)
    js.write_text(json.dumps({"key": "другой"}))  # подмена ячейки источника при том же ключе слоя
    assert k != S.key(ctx, "T19p", "SBER", 2018, root)
    js.unlink()
    assert S.key(ctx, "T19p", "SBER", 2018, root) is None  # источник не готов — ключа нет


def test_cache_key_for_year_ignores_later_source_years(tmp_path):
    """Параметры даты d зависят от строк ≤ d: ключ якоря 2017 не зависит от ячеек источника 2018; ключ 2018 — зависит."""
    fake_source(tmp_path, (2017, 2018))
    ctx = {"matrix": "m", "code": "c", "forms": ("exp",)}
    k17, k18 = S.key(ctx, "T19p", "SBER", 2017, tmp_path), S.key(ctx, "T19p", "SBER", 2018, tmp_path)
    fake_source(tmp_path, (2018,), salt="новый")
    assert S.key(ctx, "T19p", "SBER", 2017, tmp_path) == k17 and S.key(ctx, "T19p", "SBER", 2018, tmp_path) != k18


def test_code_sha_covers_layer_files():
    import hashlib
    from pathlib import Path
    assert {"st16_layers.py", "st16_cell.py", "st16_stages.py", "st14_forms.py"} <= set(S.CODE_FILES)
    pkg = Path(S.__file__).resolve().parent
    h = hashlib.sha256(store.code_sha(pkg).encode())
    for n in S.CODE_FILES:
        h.update(n.encode() + (pkg / n).read_bytes())
    assert S.code_sha() == h.hexdigest()


@pytest.fixture
def forms11(eight, monkeypatch):  # noqa: F811
    """Ступени круга 6–7 и одиннадцать форм включены на время теста; словари процесса возвращаются как были."""
    from models_v2.gl3v.xgbtik import otchet_vybor, st2_stages, st14_forms
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    S.register()
    st14_forms.enable()
    yield
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


@pytest.mark.skipif(not (consts.CELLS / "T19sp" / "SBER_h22_2017.json").exists(), reason="ячейки слоёв не посчитаны (data/ вне git)")
@pytest.mark.parametrize("src, names", [(S.SRC, ("T19p", "T19s", "T19sp")), (S.SRC0, ("T19p_0", "T19s_0", "T19sp_0"))])
def test_real_dev_anchor_2017_nesting(forms11, src, names):
    """Реальные ячейки, якорь 2017 (dev, t⁺ ≤ 31.12.2021): строки с параметром 0 — ряд формы источника побитно; пол ≥ входа; срез → пол с κ = 0 = срез; у первой даты параметры 0."""
    rows = ocenka.read_stage(src, S.H, (2017,), ocenka.DEV["tmax"], consts.CELLS, strict=False).reset_index(drop=True)
    fr = ocenka.form_frames(rows)
    got = {}
    for st in names:
        parts = [pd.read_parquet(store.paths(st, t, S.H, 2017, consts.CELLS)[0], filters=[("tdate", "<=", ocenka.DEV["tmax"])]) for t in data.TICKERS]
        got[st] = pd.concat(parts, ignore_index=True)
        assert len(got[st]) == len(rows) and (got[st]["date"].max() <= pd.Timestamp("2017-12-31"))
    p, s, sp = (got[n].set_index(["ticker", "date"]).loc[pd.MultiIndex.from_frame(rows[["ticker", "date"]])] for n in names)
    for form, fdf in fr.items():
        f0 = fdf["f"].to_numpy()
        assert np.array_equal(p[f"f_{form}"].to_numpy()[p[f"pa_{form}"].to_numpy() == 0], f0[p[f"pa_{form}"].to_numpy() == 0])
        assert (p[f"f_{form}"].to_numpy() >= f0).all()
        z = (s[f"pa_{form}"].to_numpy() == 0)
        assert np.array_equal(s[f"f_{form}"].to_numpy()[z], f0[z])
        k0 = sp[f"pb_{form}"].to_numpy() == 0
        assert np.array_equal(sp[f"f_{form}"].to_numpy()[k0], s[f"f_{form}"].to_numpy()[k0])
        first = (rows["date"] == rows["date"].min()).to_numpy()
        assert (p[f"pa_{form}"].to_numpy()[first] == 0).all() and np.array_equal(p[f"f_{form}"].to_numpy()[first], f0[first])
