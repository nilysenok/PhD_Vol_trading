"""Guarded round841 input geometry/precontrol only; no response or head fit."""
from hashlib import sha256
import argparse
import json
from .options_guard841 import preflight
from .a1_input840 import ROOT

OUT = ROOT/'early_841_inputs'


def intent(permit, check):
    value = dict(scope=permit['scope'], permit=permit, purpose='SOURCE_GEOMETRY_NO_HEAD_OR_QUALITY')
    raw = (json.dumps(value, indent=2, sort_keys=True)+'\n').encode()
    if check:
        if (OUT/'RUN_INTENT.json').read_bytes() != raw: raise ValueError('841_INTENT_CHANGED')
    else:
        with (OUT/'RUN_INTENT.json').open('xb') as stream: stream.write(raw)


def run(check=False):
    permit = preflight(__file__)
    if check:
        if not (OUT/'manifest.json').exists(): raise ValueError('841_NO_COMPLETE_REPLAY')
    else:
        OUT.mkdir(exist_ok=True)
        if any(OUT.iterdir()): raise ValueError('841_PRESERVE_PRIOR_ATTEMPT')
    intent(permit, check)  # Exclusive receipt BEFORE every numerical reader.
    from pathlib import Path
    from docs.plany.gibrid.source_cboe_dated_close_api.api import load
    from .options_lineage841 import opaque
    from .options_native841 import verify_frame_keys
    from .options_source841 import Cache
    from .options_replay841 import replay
    from .a1_native840 import expected_keys
    from .own_lj_io import packet
    from .screen591 import source
    lineage = json.loads(Path(permit['lineage_manifest_path']).read_text())
    if opaque(permit['source_path']) != permit['source_file_sha256']:
        raise ValueError('841_RAW_VERSION_CHANGED')
    cache = Cache(load(Path(permit['source_api_grant_path'])))
    records, summary = {}, []
    for tag, year in (('full', 2016), ('T2019', 2018)):
        frame = source(f'{year}-12-31'); verify_frame_keys(frame, tag, permit)
        for key, arrays in replay(frame, tag, year, lineage, permit, cache):
            raw, path = packet(arrays), OUT/(key+'.npz')
            if check:
                if path.read_bytes() != raw: raise ValueError('841_PROCESS_REPLAY_DIFFERS:'+key)
            else:
                with path.open('xb') as stream: stream.write(raw)
            records[key] = dict(file=path.name, sha256=sha256(raw).hexdigest(),
                parameter_sha=str(arrays['parameter_sha']), source_native_sha=str(arrays['source_native_sha']))
            summary.append(dict(branch=tag, block=str(arrays['block']), h=int(arrays['h']),
                active=len(arrays['active']), rank=arrays['rank'].tolist(), policy=str(arrays['policy']),
                teachers=len(arrays['take']), potential=bool(arrays['potential'])))
            print(('CHECK ' if check else 'WRITE ')+key, flush=True)
    if set(records) != expected_keys(): raise ValueError('841_EXACT54_REQUIRED')
    gates = []
    for tag in ('full', 'T2019'):
        for h in (1, 5, 22):
            rows = [r for r in summary if r['branch'] == tag and r['h'] == h]
            quarters = [r for r in rows if 'Q' in r['block']]
            outer = [r for r in rows if 'Q' not in r['block']]
            wins = sum(r['potential'] for r in quarters)
            gates.append(dict(branch=tag, h=h, quarters=wins, total=len(quarters), outer=outer[0]['potential'],
                passed=4*wins >= 3*len(quarters) and outer[0]['potential']))
    value = dict(scope=permit['scope'], permit=permit, arrays=records, blocks=summary, gates=gates,
        passed=all(g['passed'] for g in gates), head_fit=0, current_Y_reads=0, quality=0, final=0)
    raw = (json.dumps(value, indent=2, sort_keys=True)+'\n').encode()
    if check:
        if (OUT/'manifest.json').read_bytes() != raw: raise ValueError('841_MANIFEST_DIFFERS')
    else:
        with (OUT/'manifest.json').open('xb') as stream: stream.write(raw)
    print(f"POTENTIAL {sum(g['passed'] for g in gates)}/6; head fit forbidden", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ('preflight', 'run', 'check'): modes.add_argument('--'+name, action='store_true')
    args = parser.parse_args()
    if args.preflight:
        preflight(__file__); print('PASS 841 input gate; no numerical reader imported')
    else:
        run(args.check)
