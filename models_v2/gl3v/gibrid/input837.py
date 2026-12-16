"""K840 immutable dev-source guard and typed source arrays; no target reader."""
import datetime as dt
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import numpy as np

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'docs/plany/gibrid'
PUBLIC = ROOT / 'source_nfci_pit/public_early520'
ADMISSION = ROOT / 'source_nfci_pit_review/early520_admission.json'
SERIES = ('NFCI', 'ANFCI')
CODE_PATHS = ('models_v2/gl3v/gibrid/queue837.py', 'models_v2/gl3v/gibrid/input837.py',
              'models_v2/gl3v/gibrid/screen837.py', 'models_v2/gl3v/gibrid/queue831.py',
              'models_v2/gl3v/gibrid/screen831.py',
              'docs/plany/gibrid/source_nfci_pit/interface.py')


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen(path):
    committed = subprocess.check_output(['git', 'show', 'HEAD:' + str(path.relative_to(REPO))], cwd=REPO)
    assert path.read_bytes() == committed, 'registered artifact is not frozen: ' + str(path)


def guard():
    for relative in ('kartochki/K840_krug837.md', 'prospective_837/NATIVE_DRAFT.md'):
        path = ROOT / relative
        frozen(path)
    if not ADMISSION.exists():
        raise RuntimeError('STOP: exact520 independent source-model admission is absent')
    admission = json.loads(ADMISSION.read_text())
    assert admission['passed'] is True and admission['source_model_admission'] is True
    assert admission['predictor_admission'] is False, 'source gate is separate from predictor/quality gate'
    assert admission['scope'] == 'DEV2016_2018_SOURCE_ONLY'
    assert admission['responses'] == 520
    assert admission['first_friday'] == '2014-01-03'
    assert admission['last_friday'] == '2018-12-21'
    assert admission['max_origin_date'] == '2018-12-29'
    assert sha(PUBLIC / 'manifest.json') == admission['public_manifest_sha256']
    assert sha(PUBLIC / 'LINKAGE.json') == admission['linkage_sha256']
    records = json.loads((PUBLIC / 'manifest.json').read_text())
    fridays = [dt.date(2014, 1, 3) + dt.timedelta(days=7*k) for k in range(260)]
    expected = {(series, day.isoformat()) for day in fridays for series in SERIES}
    actual = {(row['series'], row['vintage_date']) for row in records}
    assert len(records) == 520 and len(actual) == 520 and actual == expected
    assert all(row['passed'] for row in records)
    for path in (ADMISSION, PUBLIC / 'manifest.json', PUBLIC / 'LINKAGE.json'):
        frozen(path)
    for relative in CODE_PATHS:
        frozen(REPO / relative)
    return admission


def admitted_archive():
    admission = guard()
    # Import source parser only after independent scope/card gates.
    from docs.plany.gibrid.source_nfci_pit.interface import MetadataArchive
    api = MetadataArchive(manifest_path=PUBLIC / 'manifest.json')
    return api, admission


def source_fields(api, origins, admission):
    days = np.asarray(origins, dtype='datetime64[D]')
    n = len(days)
    assert (days <= np.datetime64(admission['max_origin_date'])).all()
    out = dict(source_known=np.zeros(n, bool), source_value=np.full((n, 2), np.nan),
        source_vintage=np.full(n, np.datetime64('NaT'), dtype='datetime64[D]'),
        source_earliest_origin=np.full(n, np.datetime64('NaT'), dtype='datetime64[D]'),
        source_observation=np.full((n, 2), np.datetime64('NaT'), dtype='datetime64[D]'),
        source_body_sha=np.full((n, 2), '', dtype='U64'),
        source_observation_age=np.full((n, 2), -1, int),
        source_vintage_age=np.full(n, -1, int), q=np.full((n, 2), np.nan),
        c=np.full((n, 3), np.nan))
    cache = {}
    for index, day in enumerate(days):
        if day not in cache:
            origin = dt.date.fromisoformat(str(day))
            # Missing exact required Friday raises IncompleteCollection; never NA.
            cache[day] = [api.metadata_state(origin, series) for series in SERIES]
        values = cache[day]
        assert all(value.origin == dt.date.fromisoformat(str(day)) for value in values)
        assert values[0].required_friday == values[1].required_friday
        assert values[0].earliest_origin == values[1].earliest_origin
        assert values[0].earliest_origin <= values[0].origin
        assert values[0].vintage_age_days == values[1].vintage_age_days >= 2
        assert all(value.observation_age_days is None or value.observation_age_days >= 0 for value in values)
        out['source_vintage'][index] = values[0].required_friday
        out['source_earliest_origin'][index] = values[0].earliest_origin
        out['source_vintage_age'][index] = values[0].vintage_age_days
        for j, value in enumerate(values):
            out['source_body_sha'][index, j] = value.body_sha
            if value.observation_date is not None:
                out['source_observation'][index, j] = value.observation_date
                out['source_observation_age'][index, j] = value.observation_age_days
            if value.known:
                assert np.isfinite(value.value)
                out['source_value'][index, j] = value.value
        if all(value.known for value in values):
            out['source_known'][index] = True
            out['q'][index] = np.tanh(out['source_value'][index])
            elapsed = (values[0].origin - dt.date(2014, 1, 1)).days
            out['c'][index] = [np.tanh(max(value.observation_age_days for value in values) / 7.),
                np.tanh(values[0].vintage_age_days / 7.), elapsed / (5*365.25)]
    return out


def fixed_q0(api, admission):
    fridays = np.array([dt.date(2014, 1, 3) + dt.timedelta(days=7*k) for k in range(52)],
                       dtype='datetime64[D]')
    fields = source_fields(api, fridays + np.timedelta64(2, 'D'), admission)
    q0 = np.nanmedian(np.tanh(fields['source_value']), axis=0)
    assert np.isfinite(q0).all()
    old = json.loads((ROOT / 'prospective_837/metadata_manifest.json').read_text())
    np.testing.assert_array_equal(q0, np.array([old['q0'][name] for name in SERIES]))
    return q0, dict(q0_fridays=fridays, **fields)


def self_test():
    from types import SimpleNamespace
    class FakeAPI:
        def metadata_state(self, origin, series):
            if origin == dt.date(2015, 1, 12):
                raise RuntimeError('NO_COLLECTION')
            known = not (origin == dt.date(2015, 1, 6) and series == 'ANFCI')
            value = (-1. if series == 'NFCI' else 0.) if known else None
            observation = dt.date(2014, 12, 26)
            return SimpleNamespace(origin=origin, series=series,
                required_friday=dt.date(2015, 1, 2), earliest_origin=dt.date(2015, 1, 4),
                vintage_age_days=(origin - dt.date(2015, 1, 2)).days,
                observation_date=observation, observation_age_days=(origin-observation).days,
                body_sha='0'*64, known=known, value=value)
    admission = dict(max_origin_date='2018-12-29')
    fields = source_fields(FakeAPI(), np.array(['2015-01-05', '2015-01-06']), admission)
    np.testing.assert_array_equal(fields['source_known'], [True, False])
    np.testing.assert_array_equal(fields['source_value'][0], [-1., 0.])
    np.testing.assert_allclose(fields['q'][0], [np.tanh(-1.), 0.], atol=0.)
    assert np.isnan(fields['q'][1]).all() and np.isnan(fields['c'][1]).all()
    try:
        source_fields(FakeAPI(), np.array(['2015-01-12']), admission)
    except RuntimeError as error:
        assert str(error) == 'NO_COLLECTION'
    else:
        raise AssertionError('missing collection was converted into provider NA')
    print('PASS: fake typed source negative/zero/NA/missing; no real source read')
