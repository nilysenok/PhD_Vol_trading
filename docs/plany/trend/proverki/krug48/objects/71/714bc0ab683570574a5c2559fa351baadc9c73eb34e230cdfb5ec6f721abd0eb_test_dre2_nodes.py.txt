"""E3T [ARX]: узлы Z1–Z7 `nodes_at` на архивных срезах cut = 10-15, 11-02, 11-06, 11-10 против сохранённых рядов (`data/fwd/models/*`, `E1/x1.parquet`, `store.npz`, `X_w5.npz`, `state_es.parquet`, `z_tcn2026_s*.npz`).
k1 — побитно; k23, cfg8, x1 — ≤ 1e-12 (Ж-248); склад, X_w5, state_es, z — побитно на архивных днях. Сверка написана независимо от `dre2_nodes_chk` (свои сравнения)."""
import numpy as np
import pandas as pd
import pytest

from dre2_helpers import guard  # noqa: F401
from dre2_nodes_helpers import FAST_CUTS, CUT_ROW, M, ND, FS, close, clean, dtype_diff, eq, saved, saved_k1, saved_x1

ALL = list(FAST_CUTS)
RV_NAN_COLS = ("rv",)


@pytest.mark.parametrize("cut", ALL)
def test_k1_bitwise_equals_saved_and_issue_row_is_last(cut):
    n, c = clean(cut), pd.Timestamp(cut)
    ref = saved_k1()
    got = n.k1[n.k1["target_date"] <= c].reset_index(drop=True)
    r = ref[ref["target_date"] <= c].reset_index(drop=True)
    assert close(got, r, tol=0.0), "k1 (target_date ≤ %s) не побитно" % cut
    assert n.k1["d"].iloc[-1] == c and n.k1["target_date"].iloc[-1] == n.t_plus_exp and np.isnan(n.k1["rv"].iloc[-1])


@pytest.mark.parametrize("cut", CUT_ROW)
@pytest.mark.parametrize("name", ["k23", "cfg8"])
def test_row_cut_equals_saved_row_cut_is_d(name, cut):
    """Строка d = cut, пересчитанная при cut = d (K2/K3: переобучение 5 моделей; cfg8: блок месяца), = сохранённой строке полного хода (rv у выпуска NaN — не сравнивается)."""
    n, key, c = clean(cut), ND.KEY[name], pd.Timestamp(cut)
    df = getattr(n, name)
    ref = saved(name)
    ref_row = ref[ref[key] == c]
    assert len(ref_row) == 1 and df[key].iloc[-1] == c
    cols = [x for x in ref.columns if x != "rv"]
    assert close(df.tail(1), ref_row, cols=cols), "строка %s d=%s: расхождение > 1e-12" % (name, cut)
    # все прежние строки (d < cut) = сохранённым побитно (rv включая)
    prev = ref[ref[key] < c].reset_index(drop=True)
    assert eq(df.iloc[:-1].reset_index(drop=True), prev)


@pytest.mark.parametrize("name", ["k23", "cfg8"])
def test_row_cut_1110_issue_row_known_t_plus_and_prefix_equals_saved(name):
    """cut = 2026-11-10: сохранённой строки нет; префикс (d < cut) = сохранённому побитно, строка выпуска (d, t⁺_ожид, rv NaN)."""
    n, key = clean("2026-11-10"), ND.KEY[name]
    df, ref = getattr(n, name), saved(name)
    assert eq(df.iloc[:-1].reset_index(drop=True), ref[ref[key] < pd.Timestamp("2026-11-10")].reset_index(drop=True))
    assert df[key].iloc[-1] == pd.Timestamp("2026-11-10") and df["t_plus"].iloc[-1] == n.t_plus_exp == pd.Timestamp("2026-11-11") and np.isnan(df["rv"].iloc[-1])


@pytest.mark.parametrize("cut", ALL)
def test_x1_rows_equal_saved_le_1e12(cut):
    n, c = clean(cut), pd.Timestamp(cut)
    ref = saved_x1()
    assert close(n.x1[n.x1["t_plus"] <= c], ref[ref["t_plus"] <= c], tol=1e-12), "x1 (t⁺ ≤ %s)" % cut
    assert n.x1["d"].iloc[-1] == c and n.x1["t_plus"].iloc[-1] == n.t_plus_exp and np.isnan(n.x1["rv"].iloc[-1])


@pytest.mark.parametrize("cut", CUT_ROW)
def test_x1_issue_row_equals_saved_row_cut_is_d_without_rv(cut):
    """Прогноз строки d = cut не зависит от её цели: все столбцы, кроме rv, = сохранённой строке (≤ 1e-12)."""
    n, c = clean(cut), pd.Timestamp(cut)
    ref = saved_x1()
    cols = [x for x in ref.columns if x != "rv"]
    assert close(n.x1.tail(1), ref[ref["d"] == c], cols=cols)


@pytest.mark.xfail(strict=True, reason="E3T-D1: G1 автора заявляет побитно «и dtype», но разрешение datetime ≠ сохранённым файлам (Ж-248 `compare` его не видит); на значения не влияет")
def test_dtypes_equal_saved_files_exactly():
    n = clean("2026-11-06")
    bad = {nm: dtype_diff(getattr(n, nm), ref) for nm, ref in (("k1", saved_k1()), ("k23", saved("k23")), ("cfg8", saved("cfg8")), ("x1", saved_x1()))}
    assert not any(bad.values()), bad


def _prefix(R, name, got, ref):
    k = len(ref["days"])
    assert FS.same(got["days"][:k], ref["days"]), "%s: дни архива" % name
    for key in ref.keys():
        a, b = np.asarray(got[key]), np.asarray(ref[key])
        a = a[:k] if a.ndim and a.shape[0] == len(got["days"]) else a
        assert FS.same(a, b), "%s.%s не побитно" % (name, key)


@pytest.mark.parametrize("cut", ALL)
def test_store_xw5_equal_saved_on_archive_days_bitwise(cut):
    n = clean(cut)
    _prefix(None, "store.npz", FS.store_arrays(n.store), np.load(M / "store.npz"))
    _prefix(None, "X_w5.npz", n.xw, np.load(M / "X_w5.npz"))


@pytest.mark.parametrize("cut", ALL)
def test_states_e_d_equal_saved_on_archive_days_bitwise(cut):
    n, ref = clean(cut), pd.read_parquet(M / "state_es.parquet")
    got = n.states.iloc[:len(ref)].reset_index(drop=True)
    assert list(got.columns) == list(ref.columns)
    for c in ref.columns:
        a, b = got[c].to_numpy(), ref[c].to_numpy()
        if c in ("t_plus", "delta"):      # t⁺ последнего архивного дня в сохранённом файле неизвестен (NaT / NaN)
            a, b = a[:-1], b[:-1]
        assert FS.same(a, b), "state_es.%s" % c


@pytest.mark.parametrize("cut", ["2026-11-06", "2026-11-10"])
def test_z2026_five_seeds_equal_saved_bitwise_on_archive_days(cut):
    n = clean(cut)
    assert sorted(n.zmap) == [0, 1, 2, 3, 4]
    for s in n.zmap:
        z = np.load(M / f"z_tcn2026_s{s}.npz")
        pos = n.tab.index.get_indexer(pd.DatetimeIndex(z["days"]))
        use = pos >= 0
        assert use.sum() > 2000 and FS.same(n.zmap[s][2026][pos[use]], z["z"][use]), "z seed %d" % s


def test_rv_rule_for_nodes_rows_equals_saved_rv_and_t_plus_bitwise():
    """Файлы `nodes/*` rv не хранят: rv и t⁺ строки берутся из пары (d → цель) K1. Правило на всех сохранённых строках k23 и cfg8 = их rv и t⁺ побитно."""
    n = clean("2026-11-10")
    pairs = {"k23": n.k1, "cfg8": pd.DataFrame({"d": n.tab.index, "target_date": n.tab["t_plus"].to_numpy("datetime64[ms]"), "rv": n.tab["rv_next"].to_numpy(float)})}
    for name, p in pairs.items():
        ref = saved(name)
        got = ND.rv_of_pairs(ref.drop(columns="rv"), p, ND.KEY[name])
        assert FS.same(got["rv"].to_numpy(), ref["rv"].to_numpy()) and (got["t_plus"].to_numpy() == ref["t_plus"].to_numpy()).all(), name


def test_node_rows_from_nodes_dir_get_rv_from_pair_and_last_days_only(tmp_path):
    """`node_rows`: из `nodes/k23.parquet` берутся строки end_d < d < cut; rv — из пары; файла нет — None."""
    from dre2_nodes_helpers import nodes_dir_rows
    n = clean("2026-11-10")
    nd = nodes_dir_rows(tmp_path / "nodes", ["2026-11-05", "2026-11-06", "2026-11-09"], [])
    rows = ND.node_rows("k23", nd, pd.Timestamp("2026-11-04"), pd.Timestamp("2026-11-10"), n.k1)
    ref = saved("k23")
    ref = ref[ref["date"].isin(pd.to_datetime(["2026-11-05", "2026-11-06", "2026-11-09"]))].reset_index(drop=True)
    assert eq(rows, ref[list(rows.columns)])
    assert ND.node_rows("cfg8", nd, pd.Timestamp("2026-11-04"), pd.Timestamp("2026-11-10"), n.k1) is None
    assert ND.node_rows("k23", nd, pd.Timestamp("2026-11-09"), pd.Timestamp("2026-11-10"), n.k1) is None
