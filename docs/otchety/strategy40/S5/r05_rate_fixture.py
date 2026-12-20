"""Generate role-shaped, rate-only manifests without a single old parquet inside C118."""
from dataclasses import replace
import uuid

import pandas as pd

from r05_adapter import END, PAPERS, START, assemble, bind, fingerprints
from r05_input_check import make_prices, write
from r05_projection import AUX, CAMPAIGN, POLICY, digest
from r05_synthetic import fixture


def candidate(repeat=False):
    base = fixture('positive')
    s = base.rate_base_nominal.copy()
    s.iloc[0] = .055
    s.loc[pd.Timestamp('2014-03-03')] = .07
    s.loc[pd.Timestamp('2017-12-18')] = .10  # mandatory boundary even on a flat day
    s.loc[pd.Timestamp('2018-03-14')] = .08
    if repeat:
        s.loc[pd.Timestamp('2019-04-04')] = .08  # unidentifiable without the nominal witness
    s.loc[END] = .085
    s = s.sort_index()
    raw = s.reindex(pd.date_range(START, END), method='ffill').rename('stavka')
    return replace(base, rate_base_nominal=s, raw_calendar=raw)


def aux(folder, chosen):
    from s5_1734_r_artifacts import canonical
    from s5_1734_r_independent_inputs import save_selected
    root = folder/'selected'
    root.mkdir(parents=True)
    refs = {f'M10_{p}':dict(selected_sha256='0'*64) for p in PAPERS}
    refs['goals'] = {}
    for key in AUX:
        value = getattr(chosen, 'original_dividends' if key == 'dividends' else key)
        refs[key] = save_selected(root, key, value)
    dates = pd.date_range(START-pd.Timedelta(days=4), END)
    day = chosen.raw_calendar.reindex(dates, fill_value=-100.)
    refs['rate'] = save_selected(root, 'rate', day)
    identity = {k:v['selected_sha256'] for k,v in refs.items() if k != 'goals'}
    proof = dict(inputs=dict(rate=dict(selected_rate_sha256=identity['rate'])),
                 selected_sha256=identity, market_sha256='1'*64)
    blob = canonical(dict(selected_refs=refs, input_proof=proof))+b'\n'
    return dict(inputs=write(folder/'inputs.json', blob), manifest=write(root/'manifest.json', blob))


def archive(folder, role, views):
    from c104_artifacts import canonical, save_table
    from c106_book import rate_evidence
    def encoded(obj):
        return canonical(obj).encode() + b'\n'
    ref = dict(market=views[0], metadata={}, tables={})
    rate_evidence(ref)
    origin = dict(fingerprints(views), role=role, round='C118')
    stamp = dict(run_id=uuid.uuid4().hex, provenance_sha256=digest(canonical(origin).encode()))
    pin = write(folder/'provenance.json', encoded(dict(stamp, provenance=origin)))
    stamp.update(name=POLICY, strategy='S5', attempt_id=uuid.uuid4().hex)
    directory = CAMPAIGN+'_'+stamp['attempt_id']
    # The writer's pristine originals are outside the simulated C118 tree.
    separate = folder.parent/'writer'
    target = separate/directory/'primary'
    target.mkdir(parents=True)
    artifacts = {k:save_table(v, target/(k+'.parquet'), separate) for k,v in ref['tables'].items()}
    artifacts['positions'] = dict(path='unavailable')
    payload = dict(metadata=ref['metadata'], artifacts=artifacts, metrics={'synthetic':'ignored'})
    key = directory+'/manifest.json'
    sha = write(folder/key, encoded(dict(stamp, views=dict(primary=payload))))
    first = encoded(dict(stamp, status='START'))
    write(folder/directory/'START.json', first)
    last = encoded(dict(stamp, status='SUCCESS', manifest=key, manifest_sha256=sha))
    return pin, write(folder/'lifecycle.jsonl', first+last)


def make(folder, role, repeat=False):
    bind()
    chosen = candidate(repeat)
    views = assemble(chosen)
    make_prices(folder/'M10', chosen)
    pins1734 = aux(folder/'R1734', chosen)
    pins118 = archive(folder/'C118', role, views)
    return dict(pins1734=pins1734, pins118=pins118, role=role)
