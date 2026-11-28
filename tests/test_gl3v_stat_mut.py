"""Р4-STAT: мутанты ловятся (STAT_CARD): лаг 0 при h = 22; бутстрап по бумагам вместо дат; Холм с N = строки (№ 103); ряд со сдвигом +1 день; строка 2026."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.stat import boot, core, family, series as S


def size_overlap(reps, T=1000, h=22, seed=1):
    rng = np.random.default_rng(seed)
    return float(np.mean([core.dm_from_d(np.convolve(rng.normal(size=T + h - 1), np.ones(h), "valid"), h)["p1"] < 0.05 for _ in range(reps)]))


def test_mutation_lag0_at_h22_is_caught(monkeypatch):
    honest = size_overlap(500)
    assert honest < 0.10
    monkeypatch.setattr(core, "lag_of", lambda T, h: 0)  # мутант: лаг 0 при перекрытии горизонтов
    assert size_overlap(500) > 0.25  # размер раздут в разы — тест размера (test_gl3v_stat_size) на мутанте упал бы


def factor_L(T=300, seed=4):
    """Общий дневной фактор разности потерь: все бумаги даты сдвигаются вместе (межбумажная зависимость)."""
    rng = np.random.default_rng(seed)
    c = rng.normal(0.05, 0.3, T)
    dates = pd.bdate_range("2018-01-02", periods=T)
    rows = [pd.DataFrame({"date": dates, "ticker": f"T{k:02d}", "b": 2.0 + 0.0 * c, "a": 2.0 - c - rng.normal(0, 0.02, T), "rv": 1.0, "year": 2018})
            for k in range(17)]
    return pd.concat(rows, ignore_index=True)


def lam_width_by_tickers(L, B=2000, seed=0):
    """Мутант: повторная выборка по бумагам (дата-структура разрушена): Λ* по средним бумаг, выбранным с возвратом."""
    q = L.groupby("ticker")[["a", "b"]].mean().to_numpy()
    idx = np.random.default_rng(seed).integers(0, 17, (B, 17))
    lam = 100 * (q[idx, 0].mean(axis=1) / q[idx, 1].mean(axis=1) - 1)
    return float(np.percentile(lam, 90) - np.percentile(lam, 10))


def test_mutation_bootstrap_by_tickers_is_caught():
    L = factor_L()
    bt = boot.boot_m17(L, 1, 2000)
    real = bt["lam_p90"] - bt["lam_p10"]
    D = core.d_series(L).to_numpy()
    theory = 2 * 1.2816 * np.sqrt(len(D)) * D.std(ddof=1) / 2.0 * 100  # SE разности М17 при факторе по датам; М17 базы = 2
    assert real == pytest.approx(theory, rel=0.2)
    assert lam_width_by_tickers(L) < real / 3  # по бумагам интервал на порядок уже: фактор по датам потерян


def test_mutation_holm_n_equals_rows_is_caught():
    p = [0.01, 0.02, 0.03]
    got = family.holm_family(p, "main")
    assert list(got) == pytest.approx([0.09, 0.16, 0.21])  # m = 9 объявлено, строк 3
    mutant = stats.holm(np.array(p), len(p))  # мутант: N = число строк таблицы
    assert list(mutant) != pytest.approx(list(got))
    with pytest.raises(ValueError):
        family.holm_family([0.01] * 10, "main")
    assert list(family.holm_family([0.04, 0.5, 0.01], "h1x")) == pytest.approx([0.08, 0.5, 0.03])


def informed(shift=0, seed=6, T=150):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=T + 1)
    fa, fb = [], []
    for k in range(17):
        rv = rng.uniform(0.5, 2.0, T + 1)
        z = rng.normal(0, 0.1, T + 1)
        fa.append(pd.DataFrame({"date": dates, "ticker": f"T{k:02d}", "rv": rv, "f": rv * np.exp(z)}))
        fb.append(pd.DataFrame({"date": dates, "ticker": f"T{k:02d}", "rv": rv, "f": rv * np.exp(rng.normal(0, 0.4, T + 1))}))
    a = pd.concat(fa, ignore_index=True)
    if shift:
        a["f"] = a.groupby("ticker")["f"].shift(-shift)  # прогноз дня d + 1 подставлен на день d
        a = a.dropna()
        b = pd.concat(fb, ignore_index=True)
        b = b.merge(a[["date", "ticker"]], on=["date", "ticker"])
        return a, b
    return a, pd.concat(fb, ignore_index=True)


def test_mutation_series_shifted_plus_one_is_caught():
    a, b = informed()
    assert core.dm_m17([a], [b], 1, "full")["p1"] < 1e-6  # честный информированный ряд лучше шумного
    a1, b1 = informed(shift=1)
    assert core.dm_m17([a1], [b1], 1, "full")["p1"] > 0.1  # сдвиг на +1 день разрушает привязку к цели: преимущества нет
    a2, b2 = informed()
    with pytest.raises(evalq.KeyMismatch):  # ключи, сдвинутые на день, не склеиваются тихо
        core.pair_losses([a2.assign(date=a2["date"] + pd.Timedelta(days=1))], [b2], 1, "full")


def test_mutation_row_2026_does_not_pass(tmp_path):
    a, b = informed()
    extra = a.iloc[:17].assign(date=pd.Timestamp("2026-01-12"), f=1e-6)  # 17 строк 2026 с выбросом
    assert core.clip_frames([pd.concat([a, extra])])[0]["date"].max() < pd.Timestamp("2026-01-01")
    p = tmp_path / "x.parquet"
    pd.concat([a, extra]).rename(columns={"rv": "y"}).to_parquet(p)
    r = S.read_frame(p)
    assert r["date"].max().year == 2025 or r["date"].max() < pd.Timestamp("2026-01-01")
    assert len(r) == len(a)
