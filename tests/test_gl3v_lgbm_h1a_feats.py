"""В2-H1A: признаки объёма и подключение к парам. Известный ответ на синтетике; мутанты № 1, № 162, № 164 обязаны ловиться."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h1a import feats, vol, walk


def _shifted(p, k):
    out = vol.volume_feats(p).sort_values(["ticker", "date"]).reset_index(drop=True)
    for c in ("vol20", "vol60"):
        out[c] = out.groupby("ticker")[c].shift(k)
    return out


def _incl_d(p):
    """Мутант № 162: медиана окна включает день d (нет сдвига на 1)."""
    q = p[["date", "ticker", "volume"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    out = q[["date", "ticker"]].copy()
    for name, w in vol.WINDOWS.items():
        out[name] = q.groupby("ticker")["volume"].transform(
            lambda s, w=w: np.log(s.where(s > 0)) - np.log(s.where(s > 0).rolling(w, min_periods=10).median()))
    return out


def _min1(p):
    """Мутант: минимум наблюдений 1 вместо 10 (короткое окно не даёт NaN)."""
    q = p[["date", "ticker", "volume"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    out = q[["date", "ticker"]].copy()
    for name, w in vol.WINDOWS.items():
        out[name] = q.groupby("ticker")["volume"].transform(
            lambda s, w=w: np.log(s.where(s > 0)) - np.log(s.where(s > 0).rolling(w, min_periods=1).median().shift(1)))
    return out


def _zero_filled(p):
    """Мутант Д4: пропуск и нулевой объём заполнены (ffill) вместо NaN."""
    q = p.copy()
    q["volume"] = q.groupby("ticker")["volume"].transform(lambda s: s.where(s > 0).ffill())
    return vol.volume_feats(q)


def test_honest_volume_known_answer():
    assert vol.known_problems(vol.volume_feats) == []


@pytest.mark.parametrize("name,fn", [
    ("сдвиг +1 день (признак d из d+1), № 1 / № 164", lambda p: _shifted(p, -1)),
    ("сдвиг −1 день (признак d из d−1)", lambda p: _shifted(p, 1)),
    ("медиана включает день d, № 162", _incl_d),
    ("окно < 10 наблюдений не NaN", _min1),
    ("пропуск/ноль заполнены ffill, Д4", _zero_filled),
])
def test_volume_mutants_caught(name, fn):
    assert vol.known_problems(fn), name


def test_window_is_strictly_before_d_hand_answer():
    v = [10.0] * 10 + [10.0, 10.0, 1000.0, 10.0]
    p = pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=14), "ticker": "A", "volume": v})
    f = vol.volume_feats(p).sort_values("date")
    assert np.isclose(f["vol20"].iloc[12], np.log(100.0))  # медиана прошлых = 10, день d = 1000
    assert np.isclose(f["vol20"].iloc[13], np.log(1.0))  # выброс 1000 не меняет медиану прошлых 10


def test_attach_uses_row_d_not_t_plus():
    assert feats.attach_problems(feats.attach) == []

    def mutant(pr, F, names):  # № 164: ключ — дата цели t⁺
        return feats.attach(pr.assign(date=pr["tp"]), F, names)
    assert feats.attach_problems(mutant)


def _inp(n=40):
    d = pd.bdate_range("2019-01-01", periods=n)
    pr = pd.concat([pd.DataFrame({"date": d, "ticker": t}) for t in "AB"], ignore_index=True)
    F = pr.assign(vol20=np.arange(2 * n, dtype=float), vol60=1.0, lx=2.0, lx5=3.0)
    return (pr, np.zeros((len(pr), 5))), F


@pytest.mark.parametrize("group,absent", [("VOL", ["lx", "lx5"]), ("RNG", ["vol20", "vol60"])])
def test_group_has_no_columns_of_other_kind(group, absent):
    inp, F = _inp()
    Z = walk.build_matrix(inp, F, feats.GROUPS[group])
    assert Z.shape == (80, 5 + 2)
    assert not set(absent) & set(feats.GROUPS[group])
    new = Z[:, 5:]
    want = F[feats.GROUPS[group]].to_numpy(float)
    assert np.array_equal(new, want)


def test_both_is_union_and_base_adds_nothing():
    inp, F = _inp()
    assert walk.build_matrix(inp, F, feats.GROUPS["BOTH"]).shape[1] == 9
    assert walk.build_matrix(inp, F, []).shape[1] == 5
    assert feats.GROUPS["BOTH"] == feats.GROUPS["VOL"] + feats.GROUPS["RNG"]


def test_write_once_refuses_other_content(tmp_path):
    inp, F = _inp()
    p = tmp_path / "F.parquet"
    feats.write_once(F, p)
    feats.write_once(F, p)  # то же содержимое — не ошибка
    with pytest.raises(FileExistsError):
        feats.write_once(F.assign(lx=9.0), p)
