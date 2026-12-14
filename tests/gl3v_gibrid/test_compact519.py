"""Lossless storage and integrity checks on isolated synthetic panels."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import compact519 as store


@pytest.fixture
def panel(tmp_path):
    path = tmp_path / 'krug_519' / 'H519_P5_full_h1.parquet'
    anchor, _ = store.paths(path)
    path.parent.mkdir()
    anchor.parent.mkdir()
    date = pd.date_range('2019-02-04', periods=3)
    v = np.array([1.e-10, 0.02, 0.03])
    ref = pd.DataFrame(dict(ticker=['AA']*3, date=date, tp=date+pd.Timedelta(days=1),
                            rv=v, f_harj=v, baseline=v, baseline_reference=v,
                            M=[0., np.nan, 1.], L=v, D=v, state=[1, 0, 1],
                            w=v, C=v, H152_P22=v))
    ref.to_parquet(anchor, index=False)
    return path, ref.assign(x1=v, x2=v, x3=v, b1=v, b2=v, b3=v,
                            B=[-0., 0.5, 0.], H519_P5=v*2)


def test_round_trip(panel):
    path, frame = panel
    store.write(path, frame)
    raw = pd.read_parquet(path)
    assert 'M' not in raw and 'x1' in raw and 'B' in raw
    restored = store.read(path)
    pd.testing.assert_frame_equal(frame, restored, check_exact=True)
    for col in frame.select_dtypes(include='number'):
        assert frame[col].to_numpy().tobytes() == restored[col].to_numpy().tobytes()
    with pytest.raises(ValueError):
        store.write(path, frame)
    path.with_suffix('.json').unlink()
    with pytest.raises(FileExistsError):
        store.write(path, frame)


@pytest.mark.parametrize('bad', ['name', 'h', 'period', 'columns', 'inherited',
                                  'anchor_sha256', 'parquet_sha256', 'path', 'version'])
def test_bad_manifest(panel, bad):
    path, frame = panel
    store.write(path, frame)
    sidecar = path.with_suffix('.json')
    meta = json.loads(sidecar.read_text())
    meta[bad] = ['ticker', 'date'] if bad in ('columns', 'inherited') else 'wrong'
    sidecar.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        store.read(path)


@pytest.mark.parametrize('field', ['M', 'state', 'B', 'date', 'H519_P5', 'w'])
def test_changed_input(panel, field):
    path, frame = panel
    if field in ('B', 'H519_P5'):
        frame = frame.drop(columns=field)
    elif field == 'date':
        frame = frame.iloc[::-1].reset_index(drop=True)
    else:
        frame.loc[0, field] = -0. if field == 'M' else 42
    with pytest.raises((AssertionError, ValueError)):
        store.write(path, frame)
    assert not path.exists()


@pytest.mark.parametrize('anchor', [True, False])
def test_changed_file(panel, anchor):
    path, frame = panel
    store.write(path, frame)
    artifact = store.paths(path)[0] if anchor else path
    original = pd.read_parquet(artifact)
    original['rv'] *= 1.1
    original.to_parquet(artifact, index=False)
    with pytest.raises(ValueError):
        store.read(path)


@pytest.mark.parametrize('bad', ['krug_518/H519_P5_full_h1.parquet',
                                  'krug_519/H519_P5_train_h1.parquet',
                                  'krug_519/H519_P5_full_h3.parquet',
                                  'krug_518/H518_P5_full_h1.parquet'])
def test_scope(bad):
    with pytest.raises(ValueError):
        store.paths(Path(bad))


def test_cross_reader(panel, monkeypatch):
    from docs.plany.gibrid.proverka import compact519 as independent
    path, frame = panel
    monkeypatch.setattr(independent, 'DATA', path.parent.parent)
    store.write(path, frame)
    pd.testing.assert_frame_equal(independent.read(path), frame, check_exact=True)
