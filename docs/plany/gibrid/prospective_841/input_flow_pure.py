"""Pure841 entry capability/order/retry and immutable teacher-join fixtures."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import json
import sys
import numpy as np
from models_v2.gl3v.gibrid import options_input841 as entry, options_cohort841 as cohort


def check():
    # First gate rejects before dynamic reader imports and before OUT mutation.
    def reject(_): raise ValueError('PURE_REJECT_BEFORE_READER')
    old = set(sys.modules)
    with TemporaryDirectory() as folder, patch.object(entry, 'OUT', Path(folder)/'absent'), patch.object(entry, 'preflight', reject):
        try: entry.run()
        except ValueError as exc: assert str(exc) == 'PURE_REJECT_BEFORE_READER'
        else: raise AssertionError('missing gate')
        assert not entry.OUT.exists()
    assert 'docs.plany.gibrid.source_cboe_dated_close_api.api' not in set(sys.modules)-old
    # Exclusive durable intent precedes all numerical work and exact check is readonly.
    with TemporaryDirectory() as folder, patch.object(entry, 'OUT', Path(folder)):
        permit = {'scope': 'PURE_ONLY', 'sha': '0'*64}
        entry.intent(permit, False); snapshot = (entry.OUT/'RUN_INTENT.json').read_bytes()
        entry.intent(permit, True)
        assert (entry.OUT/'RUN_INTENT.json').read_bytes() == snapshot
        try: entry.intent(permit, False)
        except FileExistsError: pass
        else: raise AssertionError('intent overwritten')
        try: entry.intent(dict(permit, sha='1'*64), True)
        except ValueError: pass
        else: raise AssertionError('new permit reused')
    # Original row refs: three distinct h targets and LJ sentinels. Any Y access fails.
    class Data:
        def __init__(self, h):
            self.fields = dict(s=np.array(['2015-02-02'], dtype='datetime64[D]'),
                end=np.datetime64('2015-03-31'), v=np.array([['2015-02-03']*17], dtype='datetime64[D]'),
                L_J=np.full((1, 17), float(h)), h=np.array(h), tag=np.array('full'), block=np.array('2015Q1'))
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def __getitem__(self, key):
            assert key not in ('Y', 'r', 'rho', 'beta', 'mask19')
            return self.fields[key]
    s = np.array(['2015-02-02'], dtype='datetime64[D]'); idx = np.array([4])
    v = np.array([['2015-02-03']*3], dtype='datetime64[D]')
    for h in (1, 5, 22):
        key = f'full_2015Q1_{h}'
        lineage = {'records': {key: {'civil_native': {'path': key+'.npz', 'sha256': 'x'}}}}
        with patch.object(cohort, 'opaque', lambda _: 'x'), patch.object(cohort.np, 'load', lambda *a, **k: Data(h)):
            keys, rows = cohort.references('full', h, s, idx, v, np.array([float(h)]), lineage)
            assert keys.tolist() == [key] and rows.tolist() == [0]
            try: cohort.references('full', h, s, idx, v, np.array([99.]), lineage)
            except AssertionError: pass
            else: raise AssertionError('h-specific denominator mismatch accepted')
    print('PASS 841 entry-before-read/exclusive intent/readonly check/immutable 3h references; actual readers 0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--check', action='store_true', required=True)
    parser.parse_args(); check()
