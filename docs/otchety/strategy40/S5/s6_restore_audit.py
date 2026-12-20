"""Cross-check only generated CHECK02. No import from the S6 calculation, no strategy call."""
from io import BytesIO
import json
from pathlib import Path
import re

import pandas as pd

from r05_adapter import PROJECT, HERE, Selected, assemble, bind, compare_input_proofs, fingerprints, require
from r05_nominal import KEYS, verify_rates
from r05_projection import FIELDS, aux1734, digest, pinned, prices, unique
from r05_restore import raw1734
from s6_bridge_audit import COLS, REF

HOME = PROJECT/'data/run/strategy40/S6'
CHECK = HERE.parent/'S6/preflight'
PIN = '11d3257e96de1b1ad78438f28cb04b6779a0a02ad65638e7af9ec5b2227944c3'
EMPTY = {'events', 'crossings', 'decisions', 'orders', 'ledger'}


def lines(raw):
    return [json.loads(row, object_pairs_hook=unique) for row in raw.splitlines()]


def view(root, entry):
    obj = json.loads(pinned(root, entry['manifest'], entry['manifest_sha256']), object_pairs_hook=unique)
    require(all(obj[key] == entry[key] for key in ('attempt_id','run_id','name','strategy')),
            'manifest identity')
    return obj['views']['primary']


def frame(root, record, name):
    payload = pinned(root, record['path'], record['sha256'])
    x = pd.read_parquet(BytesIO(payload))
    require(len(x) == record['rows'] and list(x) == record['columns']
            and list(map(str,x.dtypes)) == record['dtypes'], 'C131 schema')
    cols = record['input_columns']
    require(list(x)==cols or name=='positions' and
            [k for k in cols if k!='position']+['position']==list(x), 'input columns')
    return x[cols]


def original_bytes(x, expected, name):
    require(len(x) == expected['rows'] and list(x) == expected['columns'], 'C118 rows')
    if x.empty and name in EMPTY:
        types = {c:('bool' if c=='selected' and name=='decisions' else 'object') for c in x}
        x = x.astype(types)
    require(list(map(str,x.dtypes)) == expected['dtypes'], 'C118 types '+name)
    blob = x.to_parquet(index=False)
    require(digest(blob) == expected['sha256'], 'C118 wire mismatch '+name)
    return blob


def check_role(home, log, role, day, raw, aux, pins):
    pub = home/role
    selected, old = pub/'selected', home/'generated'/role
    rows = [e for e in log if e.get('role') == role]
    setup, saved, ref = [next(e for e in rows if e['event']==key)
                         for key in ('SETUP_DONE','PUBLISHED','REFERENCE')]
    paths = {str(f.relative_to(pub)) for f in pub.rglob('*') if f.is_file()}
    require(paths == set(saved['files']) and len(paths)==265, 'changed published files')
    for key, pin in saved['files'].items():
        pinned(pub, key, pin)
    prov = json.loads((selected/'provenance.json').read_bytes())['provenance']
    require(prov['synthetic'] is True and prov['role']==role and prov['round']=='C131'
            and prov['aux_pins']==[pins['inputs'],pins['manifest']], 'synthetic scope')
    base = json.loads(pinned(old,'provenance.json',setup['pins'][0]))['provenance']
    require(base['synthetic'] is True and base['role']==role and base['round']=='C118','scope')
    before = lines(pinned(old,'lifecycle.jsonl',setup['pins'][1]))
    a, = [e for e in before if e['name']==REF and e['status']=='SUCCESS']
    original = view(old, a)
    steps = verify_rates(day, base, original)
    require(steps.iloc[0]==.055 and len(steps)==8 and day.shape==(2921,), 'steps')
    full = assemble(Selected(raw.copy(), aux['dividends'].copy(), aux['index_days'],
                             aux['index_bars'], steps, day))
    fx = fingerprints(full)
    compare_input_proofs(fx, base)
    new = json.loads((selected/'sources.json').read_bytes())
    require(all(new['inputs'][k]==fx[k] for k in FIELDS if k!='rate_view') and
            new['manifest']==a['manifest_sha256'], 'C131 provenance')
    after = lines((selected/'lifecycle.jsonl').read_bytes())
    require([e['status'] for e in after] == ['RUN_START']+['START','SUCCESS']*8+['RUN_SUCCESS']
            and [e for e in after if e['status']=='START']==[r['start'] for r in rows if r['event']=='CALL'],
            'C131 lifecycle')
    b, = [e for e in after if e['name']=='C131:REF118-S6' and e['status']=='SUCCESS']
    current = view(selected, b)
    witness = {}
    counts = {}
    for key in [*COLS,*('c105_'+k for k in KEYS)]:
        previous = original['artifacts'][key]
        result = frame(selected, current['artifacts'][key], key)
        actual = original_bytes(result, previous, key)
        require(actual==pinned(old,previous['path'],previous['sha256']), 'different bytes '+key)
        witness[key] = digest(actual)
        counts[key] = len(result)
    require(witness==ref['witness'] and ref['synthetic_originals'] is True and
            sum(counts[k] for k in COLS)==ref['rows'], 'witness')
    return dict(role=role, rows=ref['rows'], files=len(paths), tables=len(witness),
                rates=[counts['c105_'+k] for k in KEYS], orders=counts['orders'],
                nominal=witness['c105_rate_base_nominal'], candidate=fx['candidate_raw_digest'])


def check(name, pin):
    require(name in ('check02-cash.jsonl','check02-positive.jsonl'), 'scope')
    log = lines(pinned(CHECK, name, pin))
    require(log[0]['scope']=='generated' and log[-1]['event']=='PASS'
            and [r['event'] for r in log if r['event'] in ('PUBLISHED','REFERENCE')]
            == ['PUBLISHED']*2+['REFERENCE']*2, 'publication order')
    home = Path(log[2]['root'])
    require(log[2]['event']=='FIXTURES' and home.parent==HOME and home.resolve()==home
            and re.fullmatch('bridge-[a-zA-Z0-9_-]+',home.name),'only synthetic inputs')
    base = home/'generated'
    folder = base/'1734'
    pins = dict(inputs=digest((folder/'inputs.json').read_bytes()),
                manifest=digest((folder/'selected/manifest.json').read_bytes()))
    day = raw1734(folder, pins)
    aux, raw = aux1734(folder, pins), prices(base/'M10')
    results = [check_role(home, log, role, day, raw, aux, pins) for role in ('author','independent')]
    require(dict(results[0], role='independent')==results[1], 'role parity')
    return results


def main():
    bind()
    log = lines(pinned(CHECK,'check02.jsonl',PIN))
    require(log[-1]['event']=='PASS', 'incomplete CHECK')
    pairs = [e for e in log if e['event']=='PAIR']
    require(len(pairs)==2, 'both scenarios')
    for pair in pairs:
        print(json.dumps({pair['name']:check(pair['name'],pair['digest'])},sort_keys=True))


if __name__ == '__main__':
    main()
