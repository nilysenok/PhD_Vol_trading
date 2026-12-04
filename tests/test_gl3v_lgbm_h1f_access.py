"""В4-H1F: фильтр дат ПРИ чтении входов (строки ≥ 2026-03-02 не попадают в память), восстановление `common.data`. Синтетические parquet во временном каталоге.

Мутант «без фильтра» (копия `access.py`, прокладка читает целиком) — строка 2026-03-02 попадает в результат: ловится.
"""
import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_h1f_syn import mutant

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1f import access, spec

D = pd.to_datetime(["2021-12-30", "2021-12-31", "2022-01-03", "2026-02-27", "2026-03-02", "2026-03-03"])


def write(path, kind: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"date": D.date if kind == "date32" else D, "ticker": "A", "rv": np.arange(len(D), dtype=float) + 1})
    df.to_parquet(path)


@pytest.mark.parametrize("kind", ["date32", "ts"])
def test_read_filtered_drops_rows_at_read_for_both_date_types(tmp_path, kind):
    p = tmp_path / f"{kind}.parquet"
    write(p, kind)
    got = pd.to_datetime(access.read_filtered(p, spec.FWD_FROM)["date"])
    assert got.max() == pd.Timestamp("2026-02-27") and len(got) == 4
    dev = pd.to_datetime(access.read_filtered(p, access.limit_of("dev"))["date"])
    assert dev.max() == pd.Timestamp("2021-12-31") and len(dev) == 2


def test_limits_are_the_declared_ones():
    assert access.limit_of("full") == pd.Timestamp("2026-03-02") and access.limit_of("dev") == pd.Timestamp("2022-01-01")


def test_mutant_without_filter_is_caught(tmp_path):
    p = tmp_path / "f.parquet"
    write(p, "date32")
    bad = mutant("models_v2.gl3v.lgbm_h1f.access", ("return read_filtered(path, self.limit, **kw)", "return pd.read_parquet(path, *a, **kw)"))
    honest = access._Shim([p], spec.FWD_FROM).read_parquet(p)
    mutated = bad._Shim([p], spec.FWD_FROM).read_parquet(p)
    assert pd.to_datetime(honest["date"]).max() < spec.FWD_FROM
    assert pd.to_datetime(mutated["date"]).max() >= spec.FWD_FROM, "мутант читает всё — тест фильтра обязан его отличать"


def test_other_files_are_not_filtered(tmp_path):
    p, q = tmp_path / "in.parquet", tmp_path / "other.parquet"
    write(p, "date32")
    write(q, "date32")
    sh = access._Shim([p], spec.FWD_FROM)
    assert len(sh.read_parquet(q)) == len(D) and len(sh.read_parquet(p)) == 4 and sh.calls == [(str(p), "2026-03-02")]


def test_source_routes_data_load_through_predicate_and_restores_state(tmp_path):
    cols = data.feature_cols()
    d = pd.bdate_range("2025-12-15", "2026-03-10")
    base = {"date": list(d.date) * 17, "ticker": np.repeat(list(data.TICKERS), len(d)), "rv": 1.0}
    df = pd.DataFrame(base).assign(**{c: 0.5 for c in cols if c != "rv"})
    root = tmp_path / "ext"
    f = root / "moex_volatility/data/features/features_all.parquet"
    f.parent.mkdir(parents=True)
    df.to_parquet(f)
    old = (data.pd, data.FEATURES_DISS, data.FEATURES_PIT_V3)
    seen, orig = [], access.read_filtered
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(access, "read_filtered", lambda path, limit, **kw: seen.append(orig(path, limit, **kw)) or seen[-1])
        with access.source(root, access.limit_of("full")) as sh:
            assert data.pd is sh and data.FEATURES_DISS == f
            p = data.load("full", "diss")
    assert sh.calls == [(str(f), "2026-03-02")] and p["date"].max() <= pd.Timestamp("2026-02-27")
    assert (data.pd, data.FEATURES_DISS, data.FEATURES_PIT_V3) == old
    n_all, n_ok = len(df), int((pd.to_datetime(df["date"]) < spec.FWD_FROM).sum())
    assert len(seen) == 1 and len(seen[0]) == n_ok < n_all, "в память пришли только строки до 2026-03-02"
