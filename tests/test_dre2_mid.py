"""E5T / лист E4a, `dre2_mid` (К6): w5_path (№ 43/52), временный файл W5-G, заглушка Д4 (1,0 / 7,0), PIT, θ^Y (№ 146), with_stub, state_from, theta_meta. Сохранённые ряды — только чтение."""
import contextlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dre2_helpers import ROOT, guard, refuses  # noqa: F401  (torch первым)
from dre2_mid_helpers import PARAM, data, month_start, run_issue, same
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_walk as WW
from models_v2.s19 import dre2_frame as FR
from models_v2.s19 import dre2_mid as M

T = pd.Timestamp


# ---- E4a-OTK1: подмена r_loss.W5G (№ 43/52) ----
def test_w5_path_restores_on_exit_and_on_exception_and_nested():
    orig = RL.W5G
    with M.w5_path("/nonexistent/a.parquet"):
        assert RL.W5G == Path("/nonexistent/a.parquet")
        with M.w5_path("/nonexistent/b.parquet"):
            assert RL.W5G == Path("/nonexistent/b.parquet")
        assert RL.W5G == Path("/nonexistent/a.parquet")
    assert RL.W5G == orig
    with contextlib.suppress(RuntimeError):
        with M.w5_path("/nonexistent/c.parquet"):
            raise RuntimeError("внутри")
    assert RL.W5G == orig


def test_w5_tmpfile_outside_project_and_removed_after_exit():
    w5, _ = M.w5_at(data()["X"], data()["PIT"], data()["CANON"])
    with M.w5_tmpfile(w5) as f:
        d = Path(f).parent
        assert Path(f).is_file() and not str(f).startswith(str(ROOT)) and str(f).startswith(str(Path(tempfile.gettempdir()).resolve())) or str(f).startswith(tempfile.gettempdir())
        assert same(pd.read_parquet(f), w5)
    assert not d.exists(), "временный каталог W5-G не удалён"
    with contextlib.suppress(RuntimeError):
        with M.w5_tmpfile(w5) as f:
            d = Path(f).parent
            raise RuntimeError("x")
    assert not d.exists(), "каталог не удалён при исключении"


def test_assemble_reads_w5g_from_tmp_file_not_archive_and_restores(monkeypatch):
    seen, orig_assemble = [], RW.assemble
    monkeypatch.setattr(RW, "assemble", lambda *a, **k: (seen.append(Path(RL.W5G)), orig_assemble(*a, **k))[1])
    monkeypatch.setattr(WW, "assemble", lambda *a, **k: seen.append(Path(RL.W5G)))
    before = RL.W5G
    run_issue(data()["STARTS"][-1] + 3, 1.0)
    assert len(seen) >= 2 and all(p != before and not str(p).startswith(str(ROOT)) for p in seen), "assemble прочитал W5-G архива или файл внутри проекта: %s" % seen
    assert RL.W5G == before


def test_wa1_at_refuses_without_w5():
    r = run_issue(data()["STARTS"][-1] + 3, 1.0)
    refuses(SystemExit, M.wa1_at, r["ctx"], r["state"], r["rck"], positions={r["a"]})      # архивный W5-G не подставляется молча


def test_rck_wa1_write_only_to_tempdir(monkeypatch):
    writes, orig = [], pd.DataFrame.to_parquet
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, p, *a, **k: (writes.append(str(p)), orig(self, p, *a, **k))[1])
    run_issue(data()["STARTS"][-1] + 3, 1.0)
    assert writes and not [w for w in writes if str(ROOT) in w], "выходы E4a записаны в проект: %s" % writes


# ---- E4a-PIT2: заглушка Д4 ----
def _stub_cmp(n, frame_m=FR.frame_m):
    r1, r7 = run_issue(n, 1.0, frame_m), run_issue(n, 7.0, frame_m)
    return {k: same(r1[k].drop(columns=["rv"]), r7[k].drop(columns=["rv"])) for k in ("w5", "rck", "wa1")}, r1, r7


@pytest.mark.parametrize("where,off", [("month_start", 1), ("mid_month", 9)])
def test_stub_1_and_7_give_bitwise_equal_outputs(where, off):
    a = month_start("2026-10")
    ok, r1, r7 = _stub_cmp(a + off)
    assert all(ok.values()), (where, ok)
    assert not same(r1["rck"], r7["rck"]), "тест нечувствителен: столбец rv выхода обязан нести саму заглушку"
    cols = [c for c in PARAM if c in data()["RCK"].columns]
    A = r1["a"]
    n = a + off
    assert same(r1["rck"].loc[A:n - 1, cols + ["C"]], data()["RCK"].loc[A:n - 1, cols + ["C"]]), "параметры месяца и C до выпуска ≠ архиву"


def test_stub_test_is_sensitive_to_issue_row_in_pool_mutant(monkeypatch):
    """Мутация «строка выпуска в пуле» (t⁺ := d, № 164): равенство заглушек обязано ломаться."""
    a = month_start("2026-10")
    orig = RL.pool_of

    def pool_mut(arch, D, x, p):
        xd = pd.DatetimeIndex(x["d"])
        tp = np.asarray(xd, "datetime64[ns]")
        q = YA.closed_pool(tp, xd, xd[p])
        return q[np.argsort(tp[p], kind="stable")] if False else q[np.argsort(tp[q], kind="stable")]
    monkeypatch.setattr(RL, "pool_of", pool_mut)
    ok, _, _ = _stub_cmp(a + 1)
    monkeypatch.setattr(RL, "pool_of", orig)
    assert not ok["rck"], "мутант «строка выпуска в пуле» не меняет rck — тест заглушки слеп"


# ---- E4a-PIT1: порча rv, c, p пар t⁺ > D ----
def test_pit_corrupting_pairs_after_D_changes_no_row_up_to_D_and_closed_pairs_do():
    D = data()
    X, FEAT = D["X"], D["FEAT"]
    a = month_start("2026-10")
    Dd = X["d"][a]
    x2, f2 = X.copy(), FEAT.copy()
    late = (x2["t_plus"] > Dd).to_numpy()
    x2.loc[late, "rv"] *= 7.0
    f2.loc[f2.index > Dd, ["c", "p", "rv"]] *= 7.0
    w5a, gapa = M.w5_at(X, D["PIT"], D["CANON"])
    w5b, gapb = M.w5_at(x2, D["PIT"], D["CANON"])
    m = (X["d"] <= Dd).to_numpy()
    assert same(w5a.loc[m, ["beta", "F"]], w5b.loc[m, ["beta", "F"]]), "w5: β, F строк d ≤ D изменились от порчи будущего"
    ra, ca = M.rck_at(X, gapa, FEAT, w5a, positions={a})
    rb, cb = M.rck_at(x2, gapb, f2, w5b, positions={a})
    cols = [c for c in PARAM if c in ra.columns]
    assert same(ra.loc[a:a, cols + ["C"]], rb.loc[a:a, cols + ["C"]]), "rck: параметры и C на D зависят от пар t⁺ > D"
    wa, wb = M.wa1_at(ca, D["STATE"], ra, w5=w5a, positions={a}), M.wa1_at(cb, D["STATE"], rb, w5=w5b, positions={a})
    cw = [c for c in ("lam", "c", "m", "n_train", "th_a", "C") if c in wa.columns]
    assert same(wa.loc[a:a, cw], wb.loc[a:a, cw]), "wa1: параметры и C на D зависят от пар t⁺ > D"
    x3 = X.copy()
    x3.loc[~late, "rv"] *= 7.0                                        # чувствительность: порча закрытых пар обязана менять
    w5c, gapc = M.w5_at(x3, D["PIT"], D["CANON"])
    rc, _ = M.rck_at(x3, gapc, FEAT, w5c, positions={a})
    assert not same(ra.loc[a:a, cols], rc.loc[a:a, cols]), "тест нечувствителен к порче закрытых пар"


# ---- E4a-PIT3 / № 146: θ^Y — год даты переоценки D ----
def test_theta_year_of_refit_date_for_pool_and_forecast_and_mutation_caught():
    import io
    D = data()
    X = D["X"]
    a = month_start("2026-03")
    w5, gap = M.w5_at(X, D["PIT"], D["CANON"])
    rck, ctx = M.rck_at(X, gap, D["FEAT"], w5, positions={a})
    F = WW.feats(D["STATE"], X)
    calls, orig = [], WW.fit_month
    monkey = lambda ctx_, y, ok, P, days, c0, ref, zero=False: (calls.append((np.asarray(y).copy(), np.asarray(P).copy())), orig(ctx_, y, ok, P, days, c0, ref, zero))[1]  # noqa: E731
    WW.fit_month = monkey
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            parts = WW.walk(ctx, F, "dyn", D["RCK"]["C"].to_numpy(float), {a}, quiet=True)
    finally:
        WW.fit_month = orig
    y, P = calls[0]
    assert np.array_equal(y, F[2026]["dyn"], equal_nan=True) and not np.array_equal(F[2025]["dyn"][P], F[2026]["dyn"][P], equal_nan=True)
    yr = pd.DatetimeIndex(X["d"]).year.to_numpy()
    Fm = dict(F)
    Fm[2026] = dict(F[2026], dyn=np.array([F[min(max(int(g), 2018), 2026)]["dyn"][i] for i, g in enumerate(yr)]))     # θ года самой пары
    with contextlib.redirect_stdout(io.StringIO()):
        pm = WW.walk(ctx, Fm, "dyn", D["RCK"]["C"].to_numpy(float), {a}, quiet=True)
    assert not (np.array_equal(parts[0][2]["theta"], pm[0][2]["theta"]) and np.array_equal(parts[0][2]["C"], pm[0][2]["C"])), "мутант «θ года пары» не пойман"


# ---- with_stub, state_from, theta_meta ----
def test_with_stub_known_answer_and_refusal():
    f = data()["FEAT"]
    g = M.with_stub(f, f.index.max() + pd.Timedelta(days=1), 3.0)
    last = g.iloc[-1]
    assert len(g) == len(f) + 1 and last["c"] == 1.5 and last["p"] == 1.5 and last["seg"] == f["seg"].iloc[-1]
    assert last.drop(["c", "p", "seg"]).isna().all() and g.index[-1] == f.index.max() + pd.Timedelta(days=1)
    assert same(g.iloc[:-1].reset_index(), f.reset_index()), "исходные строки feat не должны меняться"
    for bad in (f.index.max(), f.index.max() - pd.Timedelta(days=3)):
        refuses(SystemExit, M.with_stub, f, bad)


def _prep(n=30, first="2025-12-01"):
    days = pd.bdate_range(first, periods=n)
    z = np.ones(n)
    return dict(days=days, seg=np.zeros(n, int), K=np.full(n, 50), rv=np.ones(n), n_flat=np.zeros(n, int), s_ya=z)


def test_state_from_refusals_before_any_compute():
    p = _prep()
    refuses(SystemExit, M.state_from, p, {"2026": {"s_end": 0}}, (2026, 2027))              # нет θ^2027: отказ, не подстановка θ другого года
    s_end = int((p["days"] < T(2026, 1, 1)).sum())
    refuses(SystemExit, M.state_from, p, {"2026": {"s_end": s_end + 1, "dyn": [1], "perm": [1]}}, (2026,))   # s_end ≠ числу сессий < 01.01.2026 (история склада изменилась)


def test_theta_meta_refuses_foreign_version_or_code(monkeypatch):
    th = M.theta_meta()
    assert set(map(str, WD.YEARS)) <= set(th) and all(k in th[str(Y)] for Y in WD.YEARS for k in ("dyn", "perm", "s_end"))
    ok = dict(WD.read_meta(Path(WD.OUT)))
    for k, v in (("v", "wa-state-0"), ("code_sha256", "0" * 64)):
        monkeypatch.setattr(WD, "read_meta", lambda p, k=k, v=v: {**ok, k: v})
        refuses(SystemExit, M.theta_meta)


def test_wa_state_at_historical_cut_is_prefix_of_saved_state():
    from models_v2.s17.fwd_src import Src
    cut = T("2026-10-15")
    st = M.wa_state_at(cut, Src())
    D = data()
    assert same(st, D["STATE"][D["STATE"]["date"] <= cut])


def test_w5_at_gap_is_pit_not_real_gap():
    D = data()
    _, gap = M.w5_at(D["X"], D["PIT"], D["CANON"])
    ref = pd.read_csv(M.REF["gap"], comment="#")["gap_pit"].to_numpy(int)
    assert np.array_equal(ref[: len(gap)], gap[: len(ref)])
