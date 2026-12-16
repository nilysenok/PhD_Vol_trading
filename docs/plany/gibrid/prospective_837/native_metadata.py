"""Frozen reviewed partial-source metadata on old native dates; no responses."""
import datetime as dt
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from docs.plany.gibrid.source_nfci_pit.interface import MetadataArchive

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SNAPSHOT = ROOT / 'source_nfci_pit_review/partial_snapshot.json'
SERIES = ('NFCI', 'ANFCI')


def archive():
    snapshot = json.loads(SNAPSHOT.read_text())
    assert snapshot['scope'] == 'PARTIAL_METADATA_ONLY_NO_MODEL'
    assert not snapshot['source_model_admission']
    publication = json.loads((ROOT / 'source_nfci_pit_review/publication_validation.json').read_text())
    assert publication['status'] == 'PASS_PUBLIC_REDACTED_153_METADATA_EQUIVALENCE'
    assert publication['original_sha256'] == snapshot['manifest_sha256']
    assert publication['historical_partial_snapshot_sha256'] == sha256(SNAPSHOT.read_bytes()).hexdigest()
    assert publication['records'] == 153 and not publication['source_model_admission']
    linkage_path = ROOT / 'source_nfci_pit/public/LINKAGE.json'
    assert sha256(linkage_path.read_bytes()).hexdigest() == publication['linkage']['linkage_sha256']
    linkage = json.loads(linkage_path.read_text())
    link = next(row for row in linkage['links'] if row['original_path'] == 'frozen153_manifest.json')
    assert link['original_sha256'] == snapshot['manifest_sha256']
    assert link['public_sha256'] == publication['public_sha256']
    assert link['other_parsed_fields_unchanged'] and link['removed_set_cookie_fields'] == 153
    frozen_manifest = ROOT / 'source_nfci_pit/public/frozen153_manifest.json'
    assert sha256(frozen_manifest.read_bytes()).hexdigest() == publication['public_sha256']
    api = MetadataArchive(manifest_path=frozen_manifest)
    allowed = {(r['series'], r['friday']): r['sha256'] for r in snapshot['records']}
    api.records = {key: value for key, value in api.records.items() if key in allowed}
    assert set(api.records) == set(allowed)
    assert all(value['sha256'] == allowed[key] for key, value in api.records.items())
    return api, allowed


def state(api, allowed, origin):
    result = [api.metadata_state(origin, series) for series in SERIES]
    for row in result:
        assert allowed[(row.series, row.required_friday.isoformat())] == row.body_sha
        assert row.earliest_origin <= row.origin
    assert result[0].required_friday == result[1].required_friday
    assert result[0].vintage_age_days == result[1].vintage_age_days
    return result


def run(check=False):
    api, allowed = archive()
    q0_rows = []
    friday = dt.date(2014, 1, 3)
    while friday.year == 2014:
        for value in state(api, allowed, friday + dt.timedelta(days=2)):
            assert value.earliest_origin < dt.date(2015, 1, 1)
            q0_rows.append(dict(series=value.series, friday=friday,
                known=value.known, value=value.value,
                q=np.tanh(value.value) if value.known else np.nan,
                body_sha=value.body_sha))
        friday += dt.timedelta(days=7)
    q0_frame = pd.DataFrame(q0_rows)
    assert len(q0_frame) == 104
    q0 = q0_frame.groupby('series').q.median()
    assert np.isfinite(q0).all()
    outputs, daily = [], []
    reference = {}
    for branch in ('full', 'T2019'):
        for block in ('2015Q1', '2015Q2'):
            for h in (1, 5, 22):
                path = ROOT / 'early_835' / f'{branch}_{block}_{h}.npz'
                with np.load(path, allow_pickle=False) as data:
                    # Explicit allowlist: no r, Y, anchor values or forecasts.
                    s, v = data['train_s'].copy(), data['train_v'].copy()
                    names, idx = data['names'].copy(), data['train_i'].copy()
                assert (v[:, 2] < np.datetime64('2015-04-01')).all()
                if branch == 'full':
                    reference[(block, h)] = (s, v, idx, names)
                else:
                    for got, old in zip((s, v, idx, names), reference[(block, h)]):
                        np.testing.assert_array_equal(got, old)
                states = {}
                for date in np.unique(s):
                    origin = dt.date.fromisoformat(str(date))
                    rows = state(api, allowed, origin)
                    known = all(row.known for row in rows)
                    q = np.array([np.tanh(row.value) for row in rows]) if known else np.full(2, np.nan)
                    ages = [row.observation_age_days for row in rows]
                    c = np.array([np.tanh(max(ages) / 7.),
                                  np.tanh(rows[0].vintage_age_days / 7.),
                                  (origin - dt.date(2014, 1, 1)).days / (5 * 365.25)]) if known else np.full(3, np.nan)
                    states[date] = (rows, known, q, c)
                    if h == 1:
                        daily.append(dict(branch=branch, block=block, origin=origin,
                            friday=rows[0].required_friday, known=int(known),
                            NFCI=rows[0].value, ANFCI=rows[1].value,
                            observation_age_N=ages[0], observation_age_A=ages[1],
                            vintage_age=rows[0].vintage_age_days,
                            qN=q[0], qA=q[1], c0=c[0], c1=c[1], c2=c[2],
                            shaN=rows[0].body_sha, shaA=rows[1].body_sha))
                for j, name in enumerate(names):
                    take = s[idx == j]
                    usable = [states[date] for date in take if states[date][1]]
                    q = np.array([row[2] for row in usable]).reshape(-1, 2)
                    c = np.array([row[3] for row in usable]).reshape(-1, 3)
                    z = np.column_stack((np.ones(len(c)), c))
                    if len(c):
                        residual = q - z @ np.linalg.lstsq(z, q, rcond=1.e-12)[0]
                        rank = np.linalg.matrix_rank(z, tol=1.e-12)
                        rank_q = np.linalg.matrix_rank(np.column_stack((z, q)), tol=1.e-12)
                        rmax = float(abs(residual).max())
                    else:
                        rank = rank_q = 0
                        rmax = np.nan
                    vintages = len({row[0][0].required_friday for row in usable})
                    levels = len({tuple(row) for row in q})
                    outputs.append(dict(branch=branch, block=block, h=h, ticker=name,
                        native_rows=len(take), known_rows=len(q), vintages=vintages,
                        distinct_q=levels, rank_c=rank, rank_cq=rank_q,
                        residual_max=rmax,
                        metadata_minimum=int(len(q) >= 22 and vintages >= 4 and levels >= 3)))
    frame = pd.DataFrame(outputs)
    summary = frame.groupby(['branch', 'block', 'h']).agg(
        names=('ticker', 'size'), paired_rows=('native_rows', 'sum'),
        minimum_names=('metadata_minimum', 'sum'), min_rows=('native_rows', 'min'),
        max_rows=('native_rows', 'max'), min_vintages=('vintages', 'min'),
        max_vintages=('vintages', 'max')).reset_index()
    payload = {'native_partial_personal.csv': frame.to_csv(index=False).encode(),
        'native_partial_summary.csv': summary.to_csv(index=False).encode(),
        'native_partial_daily.csv': pd.DataFrame(daily).to_csv(index=False).encode(),
        'q0_2014_metadata.csv': q0_frame.to_csv(index=False).encode(),
        'metadata_manifest.json': json.dumps(dict(metadata_only=True, model_admission=False,
            snapshot_sha256=sha256(SNAPSHOT.read_bytes()).hexdigest(),
            source_records=len(allowed), q0=q0.to_dict()), sort_keys=True, indent=2).encode()}
    for name, value in payload.items():
        path = HERE / name
        if check:
            assert path.read_bytes() == value, path
        else:
            path.write_bytes(value)
    print(summary.to_string(index=False))
    print('PASS: frozen partial metadata only; no responses, fits or losses')


if __name__ == '__main__':
    run('--check' in sys.argv)
