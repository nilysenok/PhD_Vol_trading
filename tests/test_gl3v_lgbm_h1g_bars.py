"""В10-H1G: бары M10 читаются с предикатом даты ПРИ чтении (замечание З4 проверки H1A): бары ≥ 2026-03-02 не попадают в кадр и не декодируются, кроме
одного пакета на границе. Синтетические parquet во временном каталоге (одна группа строк, как у реальных файлов); реальные данные не читаются.

Счётчик `spy` считает строки с begin ≥ границы среди ВСЕГО, что вернули читатели parquet (`ParquetFile.iter_batches/read*`, `pq.read_table`, `pd.read_parquet`).
Мутанты: «фильтр после загрузки» (читает файл целиком), «без досрочной остановки», «без фильтра в пакете» — каждый отличим от честного загрузчика.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_gl3v_lgbm_h1f_syn import mutant

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import guard, rng
from models_v2.gl3v.lgbm_h1g import bars, spec

CUT = spec.FWD_FROM
N_PRE, N_POST, BATCH = 6100, 5000, 500  # 6100 не кратно пакету: пакет на границе смешанный (100 до границы, 400 после)


def frame(n_pre: int = N_PRE, n_post: int = N_POST, cut=CUT) -> pd.DataFrame:
    b = list(pd.date_range(end=cut - pd.Timedelta(minutes=10), periods=n_pre, freq="10min")) + list(pd.date_range(cut, periods=n_post, freq="10min"))
    px = 100 + np.arange(len(b)) * 0.001
    return pd.DataFrame({"begin": pd.DatetimeIndex(b).astype("datetime64[ms]"), "open": px, "high": px * 1.001, "low": px * 0.999, "close": px})


def write(root: Path, t: str, df: pd.DataFrame, group: int | None = None) -> Path:
    p = root / rng.BARS_DIR / f"{t}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p, row_group_size=group)
    return p


def _rows(obj, cut) -> tuple:
    s = obj["begin"] if isinstance(obj, pd.DataFrame) else obj.column("begin").to_pandas()
    s = pd.Series(s)
    return len(s), int((s >= cut).sum())


@pytest.fixture
def spy(monkeypatch):
    """Счётчик: {'total': строк, вернувшихся читателями parquet, 'post': из них с begin ≥ CUT}."""
    acc = {"total": 0, "post": 0}

    def add(obj):
        n, k = _rows(obj, CUT)
        acc["total"] += n
        acc["post"] += k
        return obj

    orig_iter, orig_pf, orig_rt = pq.ParquetFile.iter_batches, {n: getattr(pq.ParquetFile, n) for n in ("read", "read_row_group", "read_row_groups")}, pq.read_table

    def iter_batches(self, *a, **k):
        for b in orig_iter(self, *a, **k):
            yield add(b)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", iter_batches)
    for n, f in orig_pf.items():
        monkeypatch.setattr(pq.ParquetFile, n, lambda self, *a, _f=f, **k: add(_f(self, *a, **k)))
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: add(orig_rt(*a, **k)))  # `pd.read_parquet` читает через `pq.read_table` — считается там
    return acc


def problems(loader, root: Path, spy_acc: dict) -> list:
    """Требования З4 к загрузчику: кадр без баров ≥ границы; в памяти читателя таких строк не больше одного пакета; файл прочитан не целиком."""
    bad = []
    try:
        out = loader(root, "AAA", CUT, batch=BATCH)
    except Exception as e:  # noqa: BLE001
        return [f"исключение {type(e).__name__}"]
    if len(out) != N_PRE or out["begin"].max() >= CUT:
        bad.append("в кадре бары ≥ границы или потеряны бары до неё")
    if spy_acc["post"] > BATCH:
        bad.append(f"прочитано баров ≥ границы: {spy_acc['post']} > пакета {BATCH}")
    if spy_acc["total"] >= N_PRE + N_POST:
        bad.append("файл прочитан целиком")
    return bad


def load_after_read(root, t, cut, batch=None, journal=None):
    """Мутант: «фильтр после загрузки» — файл читается целиком, режется уже в памяти (как делал бы чтец без предиката)."""
    df = pd.read_parquet(Path(root) / rng.BARS_DIR / f"{t}.parquet", columns=bars.COLS)
    return df[df["begin"] < cut].sort_values("begin").reset_index(drop=True)


def test_honest_loader_reads_predicate_at_read(tmp_path, spy):
    write(tmp_path, "AAA", frame())
    assert problems(bars.load_bars, tmp_path, spy) == []
    assert 0 < spy["post"] <= BATCH and spy["total"] < N_PRE + BATCH + 1, "читается не больше одного пакета после границы"


def test_mutant_filter_after_load_is_caught(tmp_path, spy):
    write(tmp_path, "AAA", frame())
    bad = problems(load_after_read, tmp_path, spy)
    assert any("≥ границы" in b for b in bad) and any("целиком" in b for b in bad) and spy["post"] == N_POST


def test_mutant_no_early_stop_is_caught(tmp_path, spy):
    write(tmp_path, "AAA", frame())
    m = mutant("models_v2.gl3v.lgbm_h1g.bars", ("        if not ok.all():\n            break  # дальше файла не читаем\n", ""))
    bad = problems(m.load_bars, tmp_path, spy)
    assert any("прочитано баров" in b for b in bad) and any("целиком" in b for b in bad)


def test_mutant_no_filter_in_batch_is_caught(tmp_path, spy):
    write(tmp_path, "AAA", frame())
    m = mutant("models_v2.gl3v.lgbm_h1g.bars", ("parts.append(x[ok])", "parts.append(x)"))
    assert problems(m.load_bars, tmp_path, spy)


def test_boundary_row_exactly_at_cut_is_excluded_and_row_before_is_kept(tmp_path):
    anchor = pd.Timestamp("2025-06-02")
    write(tmp_path, "AAA", frame(100, 100, cut=anchor))
    out = bars.load_bars(tmp_path, "AAA", anchor, batch=30)
    assert out["begin"].iloc[-1] == anchor - pd.Timedelta(minutes=10) and len(out) == 100
    out2 = bars.load_bars(tmp_path, "AAA", anchor + pd.Timedelta(minutes=10), batch=30)  # граница на одну строку позже
    assert out2["begin"].iloc[-1] == anchor and len(out2) == 101


def test_cut_after_forward_sample_refused_before_reading(tmp_path, spy):
    write(tmp_path, "AAA", frame())
    with pytest.raises(bars.BarsError, match="отложенная выборка"):
        bars.load_bars(tmp_path, "AAA", CUT + pd.Timedelta(days=1))
    assert spy["total"] == 0


def test_unsorted_file_refused_not_silently_truncated(tmp_path):
    df = frame(1000, 100)
    df = pd.concat([df.iloc[:600], df.iloc[600:].iloc[::-1]], ignore_index=True)  # хвост в обратном порядке
    write(tmp_path, "AAA", df)
    with pytest.raises(bars.BarsError, match="не отсортированы"):
        bars.load_bars(tmp_path, "AAA", CUT, batch=200)


def test_forbidden_path_refused(tmp_path):
    write(tmp_path, "A.full.B", frame(50, 10))
    with pytest.raises(guard.DevError):
        bars.load_bars(tmp_path, "A.full.B", CUT)


def test_empty_before_cut_refused(tmp_path):
    write(tmp_path, "AAA", frame(0, 50))
    with pytest.raises(bars.BarsError, match="пусты"):
        bars.load_bars(tmp_path, "AAA", CUT, batch=20)


def test_dev_cut_equals_h1a_loader_bitwise_on_synthetic(tmp_path):
    """Известный ответ: на dev-границе загрузчик пакета = `rng.load_bars` листа H1A (тот же кадр, те же типы)."""
    df = frame(3000, 500, cut=guard.BAR_CUT)
    write(tmp_path, "AAA", df)
    a, b = bars.load_bars(tmp_path, "AAA", guard.BAR_CUT, batch=BATCH), rng.load_bars(tmp_path, "AAA")
    pd.testing.assert_frame_equal(a, b)
    assert a["begin"].max() < guard.BAR_CUT and len(a) == 3000


def test_bars_table_uses_scope_cut_and_ticker_index(tmp_path, monkeypatch):
    calls, ks = [], []

    def fake_load(root, t, cut, batch=None, journal=None):
        calls.append((t, cut))
        return pd.DataFrame({"begin": [pd.Timestamp("2021-01-04 10:00")]})

    def fake_lx(b, k):
        ks.append(k)
        return pd.DataFrame({"date": [pd.Timestamp("2021-01-04")], "lx": [float(k)], "lx5": [np.nan]})

    monkeypatch.setattr(bars, "load_bars", fake_load)
    monkeypatch.setattr(rng, "lx_feats", fake_lx)
    for scope, cut in (("dev", pd.Timestamp("2021-12-31")), ("full", pd.Timestamp("2026-03-02"))):
        calls.clear()
        ks.clear()
        t = bars.bars_table(tmp_path, scope)
        assert [c[0] for c in calls] == list(data.TICKERS) and {c[1] for c in calls} == {cut} and ks == list(range(17))
        assert list(t["ticker"]) == list(data.TICKERS) and list(t["lx"]) == [float(k) for k in range(17)]


def test_journal_records_batches_read(tmp_path):
    write(tmp_path, "AAA", frame())
    j: list = []
    bars.load_bars(tmp_path, "AAA", CUT, batch=BATCH, journal=j)
    assert j == [("AAA", "2026-03-02", N_PRE // BATCH + 1)]
