"""Guarded A1 process/issued-feature/precontrol build; no head fit or losses."""
from hashlib import sha256
import argparse
import json
from .a1_input840 import ROOT, DOC, preflight

OUT = ROOT/'early_840_A1_inputs'


def run_intent(out, permit, native_manifest, check):
    value = dict(scope='A1_OWN_RAW_DEV_PROCESS_ONLY', permit=permit,
                 native_manifest_sha256=native_manifest, endpoints=list(permit['endpoints']),
                 purpose='PROCESS_AND_PRECONTROL_NO_HEAD_OR_QUALITY')
    raw = (json.dumps(value, indent=2, sort_keys=True)+'\n').encode()
    path = out/'RUN_INTENT.json'
    if check:
        if path.read_bytes() != raw:
            raise ValueError('A1_RUN_INTENT_CHANGED')
    else:
        with path.open('xb') as stream:
            stream.write(raw)


def run(check=False):
    permit = preflight('process', __file__)
    from .a1_native840 import preflight as native_guard, expected_keys, compare_frame_keys
    records, native_manifest = native_guard(permit)
    if check:
        if not (OUT/'manifest.json').exists():
            raise ValueError('NO_COMPLETE_A1_PROCESS_REPLAY')
    else:
        OUT.mkdir(exist_ok=True)
        if any(OUT.iterdir()):
            raise ValueError('PRESERVE_PREVIOUS_A1_PROCESS_ATTEMPT')
    run_intent(OUT, permit, native_manifest, check)
    from .screen591 import source
    from .a1_quotes840 import replay
    from .own_lj_io import packet
    manifest, summary = {}, []
    for tag, end, year in (('full', '2016-12-31', 2016), ('T2019', '2018-12-31', 2018)):
        frame = source(end)
        compare_frame_keys(frame, tag, permit)
        for key, arrays in replay(frame, tag, year, records):
            raw, path = packet(arrays), OUT/(key+'.npz')
            if check:
                if path.read_bytes() != raw:
                    raise ValueError('A1_PROCESS_REPLAY_DIFFERS:'+key)
            else:
                with path.open('xb') as stream:
                    stream.write(raw)
            manifest[key] = dict(file=path.name, sha256=sha256(raw).hexdigest(),
                parameter_sha=str(arrays['parameter_sha']),
                source_native_sha=str(arrays['source_native_sha']))
            summary.append(dict(branch=tag, block=str(arrays['block']), h=int(arrays['h']),
                potential=bool(arrays['potential']), active=int(len(arrays['active'])),
                rank_H=int(arrays['rank'][0]), rank_S=int(arrays['rank'][1]),
                teachers=len(arrays['train_s'])))
            print(('CHECK ' if check else 'WRITE ')+key, flush=True)
    if set(manifest) != expected_keys():
        raise ValueError('A1_EXACT54_REQUIRED')
    gates = []
    for tag in ('full', 'T2019'):
        for h in (1, 5, 22):
            rows = [r for r in summary if r['branch'] == tag and r['h'] == h]
            q = [r for r in rows if 'Q' in r['block']]
            outer = [r for r in rows if 'Q' not in r['block']]
            wins = sum(r['potential'] for r in q)
            gates.append(dict(branch=tag, h=h, quarters=wins, total=len(q),
                outer=outer[0]['potential'], passed=4*wins >= 3*len(q) and outer[0]['potential']))
    payload = dict(scope='A1_OWN_RAW_DEV_PROCESS_ONLY', permit=permit,
                   native_manifest_sha256=native_manifest, arrays=manifest, blocks=summary,
                   gates=gates, passed=all(r['passed'] for r in gates),
                   head_fit=0, current_Y_reads=0, quality=0, final=0)
    raw = (json.dumps(payload, indent=2, sort_keys=True)+'\n').encode()
    if check:
        if (OUT/'manifest.json').read_bytes() != raw:
            raise ValueError('A1_MANIFEST_REPLAY_DIFFERS')
    else:
        with (OUT/'manifest.json').open('xb') as stream:
            stream.write(raw)
    print(f"POTENTIAL {sum(r['passed'] for r in gates)}/6; no head fit/current losses", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ('preflight', 'run', 'check'):
        modes.add_argument('--'+name, action='store_true')
    args = parser.parse_args()
    if args.preflight:
        preflight('process', __file__)
        print('PASS A1 process gate; no source/model imported')
    else:
        run(args.check)
