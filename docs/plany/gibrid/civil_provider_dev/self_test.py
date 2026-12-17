"""Pure mocks only: no project kernels, source, oracle or market file reads."""
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import ast
import json
import sys
from guard import DOC, ROOT, ENDS, Stop, preflight


def check():
    imported = []
    import builtins
    original = builtins.__import__
    def controlled(name, *args, **kwargs):
        if name.startswith('models_v2'):
            imported.append(name)
            raise AssertionError('real source/model import before DEV grant')
        return original(name, *args, **kwargs)
    with patch.object(builtins, '__import__', controlled):
        try:
            preflight()
        except Stop as exc:
            assert str(exc) == 'STOP_CIVIL_DEV_READ_NOT_AUTHORIZED'
        else:
            raise AssertionError('default read must remain false')
        from adapter import runtime
        try:
            runtime(None)
        except Stop as exc:
            assert str(exc) == 'STOP_MISSING_PURPOSE_PERMIT'
        else:
            raise AssertionError('permit must precede actual imports')
        boundary_checks()
        mock_replay()
    assert not imported
    for path in DOC.glob('*.py'):
        ast.parse(path.read_text())
    assert [row[1] for row in ENDS] == ['2016-12-31', '2018-12-31']
    print('PASS PURE mocks: guarded imports, civil backbone15keys, no source/oracle/model reads')


def mock_replay():
    import numpy as np
    import pandas as pd
    from adapter import replay
    engine = ROOT / 'docs/plany/gibrid/source_closed_forward_origin/civil_provider'
    sys.path.insert(0, str(engine))
    from engine_provider import CivilProvider, BarReceipt
    from engine_ledger import MOSCOW, canonical, morning
    from engine_teachers import TeacherMaterializer, TargetReceipt
    H = (1, 5, 22)
    names = tuple('mock%02d' % i for i in range(17))
    def digest(arrays):
        value = sha256()
        for key, array in sorted(arrays.items()):
            value.update(key.encode()); value.update(np.asarray(array).tobytes())
        return value.hexdigest()
    class MockBank:
        def __init__(self, branch, names):
            self.branch, self.names, self.issues = branch, names, {}
            self.closed = set()
            self.history16, self.history19 = {h: [] for h in H}, {h: [] for h in H}
        def record(self, arrays):
            key = int(arrays['h']), str(arrays['s'].item())
            assert key not in self.issues
            self.issues[key] = (arrays, digest(arrays))
        def close_quarter(self, q, receipts, cut):
            assert q not in self.closed
            assert all(str(pd.Period(pd.Timestamp(key[1]), freq='Q')) == q for key in receipts)
            for h in H:
                rows = []
                for key, packet in receipts.items():
                    if key[0] != h: continue
                    issued = self.issues[key][0]
                    y, v = packet['Y'], packet['v']
                    good = (y > 0) & issued['ready19'] & (v < cut)
                    for i in np.flatnonzero(good[0]):
                        rows.append((issued['s'][0], v[0, i], i, issued['z19'][0, i], y[0, i]/issued['T0'][0, i]))
                if rows:
                    rows.sort(key=lambda row: (row[0], row[2]))
                    s, v, i, z, rho = zip(*rows)
                    self.history19[h].append((np.array(s), np.array(v), np.array(i), np.array(z), np.array(rho)))
            self.closed.add(q)
    class MockModel:
        def __init__(self, branch, prefix, bank, cut):
            assert (prefix.date.to_numpy('datetime64[D]') < cut).all()
            if cut >= np.datetime64('2015-04-01'):
                previous = str(pd.Period(pd.Timestamp(cut), freq='Q') - 1)
                assert previous in bank.closed and sum(map(len, bank.history19.values())) > 0
            self.branch, self.names, self.cut = branch, bank.names, cut
            self.level, self.contrast = {h: None for h in H}, {h: None for h in H}
            self.state = SimpleNamespace(parameters=np.ones((17, 2)), state=np.zeros((5, 17, 1)))
        def issue(self, prefix, origin, block):
            assert (prefix.date.to_numpy('datetime64[D]') < origin).all()
            packets = []
            for h in H:
                packet = dict(branch=np.array(self.branch), names=np.array(self.names),
                    s=np.array([origin]), h=np.array(h), model_cut=np.array(self.cut),
                    state_parameter_cut=np.array(self.cut), originblock=np.array(block),
                    z16=np.zeros((1, 17, 16)), z19=np.zeros((1, 17, 19)),
                    ready16=np.zeros((1, 17), bool), ready19=np.ones((1, 17), bool))
                packet.update({key: np.ones((1, 17)) for key in ('B', 'XP', 'O', 'R', 'T0', 'L_J')})
                packets.append(packet)
            return packets
    def merged(history, prefix, arrays):
        if history:
            for k, key in enumerate(('s', 'v', 'i', 'z', 'rho')):
                arrays[prefix + '_' + key] = np.concatenate([row[k] for row in history])
            return
        for key in ('s', 'v'):
            arrays[prefix + '_' + key] = np.empty(0, dtype='datetime64[D]')
        arrays[prefix + '_i'] = np.empty(0, int)
        arrays[prefix + '_z'] = np.empty((0, 16 if prefix == 'bank16' else 19))
        arrays[prefix + '_rho'] = np.empty((0, 4)) if prefix == 'bank16' else np.empty(0)
    def export_fit(label, rows, ready, arrays):
        arrays[label + '_active'] = np.empty(0, int)
        arrays[label + '_beta'] = np.empty((0, 10 if label == 'fit16' else 15))
    def labels(panel, s, names, h):
        y = np.full((len(s), 17), np.nan)
        v = np.full(y.shape, np.datetime64('NaT', 'D'))
        for i, name in enumerate(names):
            own = panel[panel.ticker == name]
            days = own.date.to_numpy('datetime64[D]'); values = own.rv.to_numpy(float)
            for j, origin in enumerate(s):
                pos = int(days.searchsorted(origin))
                if pos < len(days) and days[pos] == origin and pos+h < len(days):
                    y[j, i], v[j, i] = values[pos+h], days[pos+h]
        return y, v
    old = SimpleNamespace(H=H, merged=merged, export_fit=export_fit,
        level=SimpleNamespace(eligible=lambda history, cut: (None, {}, None)),
        contrast=SimpleNamespace(eligible=lambda history, cut: (None, {}, None)),
        trainer=SimpleNamespace(trainmask=lambda names, y, v: y > 0),
        p=SimpleNamespace(labels=labels),
        blocks=lambda year: list(pd.period_range('2015Q1', f'{year-1}Q4', freq='Q'))+[pd.Period(str(year), freq='Y')])
    api = dict(np=np, pd=pd, old=old, Model=MockModel, Bank=MockBank, digest=digest,
        Provider=CivilProvider, Receipt=BarReceipt, canonical=canonical, Moscow=MOSCOW,
        morning=morning, Materializer=TeacherMaterializer, Target=TargetReceipt)
    dates = pd.to_datetime(['2014-12-29', '2014-12-30', '2015-01-05', '2015-01-06', '2015-01-07',
                            '2015-04-01', '2015-04-02', '2015-04-03',
                            '2015-07-01', '2015-07-02', '2015-07-03',
                            '2015-10-01', '2015-10-02', '2015-10-03', '2016-01-04'])
    frame = pd.DataFrame([(name, d, 1., 0.) for d in dates for name in names
                          if not (name == names[-1] and d == pd.Timestamp('2015-01-05'))],
                         columns=['ticker', 'date', 'rv', 'jump'])
    emitted = []
    def emit(key, arrays):
        assert arrays['availability_kind'].item() == 'SIMULATED_REPLAY_CONTRACT'
        assert arrays['B'].shape[1:] == (17,)
        if key == 'full_2015Q2_1':
            assert len(arrays['bank19_i']) > 0 and len(set(arrays['bank19_weight'])) == 2
        emitted.append(key)
    recorded = [0]
    def issue_log(raw):
        entry = json.loads(raw)
        assert float.fromhex(entry['denominator_hex']) > 0
        assert entry['request']['branch'] == 'full' and entry['status'] == 'OK'
        recorded[0] += 1
    result = replay(frame, 'full', 2016, api, emit, issue_log)
    assert len(set(emitted)) == 15 and result['keys'] == 15
    assert result['request_count'] == recorded[0] == 731 * 17 * 3 and not result['oracle_as_input']


def boundary_checks():
    import numpy as np
    from validate import forecast_errors
    from adapter import assert_teacher_keys
    for a, b in ((np.array([1.+1.5e-11]), np.array([1.])),
                 (np.array([1.e-8+5.e-12]), np.array([1.e-8]))):
        assert np.allclose(a, b, atol=1.e-11, rtol=1.e-11)
        try: forecast_errors(np, a, b)
        except ValueError: pass
        else: raise AssertionError('separate absolute AND relative bounds not enforced')
    row = SimpleNamespace(key=('full', '2015-01-05', 'mock00', 1), target_day=date(2015, 1, 6))
    try: assert_teacher_keys([row], {1: []}, {1: 0}, ('mock00',), 'full')
    except ValueError: pass
    else: raise AssertionError('generic/native divergence not detected')
