"""Separately guarded A1 HEAD fit/issue/support; no scoring or outer labels."""
from hashlib import sha256
import argparse
import json
from .a1_head_guard840 import INPUT, OUT, DOC, preflight

FIELDS = ('tag', 'block', 'h', 'cut', 'end', 'names', 's', 'query_LJ', 'query_x',
          'query_ready', 'civil_s', 'civil_mu', 'civil_reason', 'active', 'rank', 'head_policy',
          'train_i', 'train_s', 'train_v', 'train_x', 'train_LJ', 'train_row', 'train_key',
          'train_quote_sha', 'query_quote_sha')


def intent(permit, check):
    raw = (json.dumps(dict(scope='A1_HEAD_NO_QUALITY', permit=permit), indent=2, sort_keys=True)+'\n').encode()
    path = OUT/'RUN_INTENT.json'
    if check:
        if path.read_bytes() != raw:
            raise ValueError('A1_HEAD_INTENT_CHANGED')
    else:
        with path.open('xb') as stream:
            stream.write(raw)


def run(check=False):
    permit, records, native = preflight(__file__)
    if check:
        if not (OUT/'manifest.json').exists():
            raise ValueError('A1_HEAD_NO_COMPLETE54')
    else:
        OUT.mkdir(exist_ok=True)
        if any(OUT.iterdir()):
            raise ValueError('PRESERVE_A1_HEAD_PREVIOUS_ATTEMPT')
    intent(permit, check)
    import numpy as np
    from . import a1_fit_math840 as math, a1_head_io840 as io
    from .own_lj_io import packet
    native_records = {r['key']: r for r in native['records']}
    anchors, manifest, summaries = {}, {}, []
    for key in sorted(records):
        with np.load(INPUT/records[key]['file'], allow_pickle=False) as data:
            arrays = {k: data[k].copy() for k in FIELDS}
        tag, h = str(arrays['tag']), int(arrays['h'])
        if key != f"{tag}_{str(arrays['block'])}_{h}":
            raise ValueError('A1_HEAD_KEY_CONTRACT')
        if tag not in anchors:
            anchors[tag] = io.anchors(native, tag)
        days, values, ledger_sha = anchors[tag]
        at = days.searchsorted(arrays['civil_s'])
        if (at >= len(days)).any() or not np.array_equal(days[at], arrays['civil_s']):
            raise ValueError('A1_HEAD_CIVIL_DOMAIN_JOIN')
        civil_lj = values[io.H.index(h), at]
        choice, specs, take = math.prepare(arrays)
        ratio, y, denominator = io.mature_responses(arrays, take, native_records) if len(take) else (np.empty(0),)*3
        certificates, parameters = math.fit(choice, specs, ratio)
        output = math.issue(arrays, choice, parameters, civil_lj)
        counts, passed = math.support(arrays, output)
        exported = {k: arrays[k] for k in ('tag', 'block', 'h', 'cut', 'end', 'names', 's', 'query_LJ',
                    'query_x', 'query_ready', 'civil_s', 'active', 'rank', 'head_policy', 'query_quote_sha')}
        exported.update(output, **certificates, fit_take=take, fit_r=ratio, fit_Y=y, fit_LJ=denominator,
            support_counts=counts, actual_support=np.array(passed),
            input_file_sha256=np.array(records[key]['sha256']),
            issued_anchor_ledger_sha256=np.array(ledger_sha), rules=np.array(['C840', 'H840', 'S840', 'K840']))
        raw, path = packet(exported), OUT/(key+'.npz')
        if check:
            if path.read_bytes() != raw:
                raise ValueError('A1_HEAD_READONLY_REPLAY_DIFFERS:'+key)
        else:
            with path.open('xb') as stream:
                stream.write(raw)
        manifest[key] = dict(file=path.name, sha256=sha256(raw).hexdigest(), policy=choice,
                             actual_support=passed, fitted=[r for r in ('C', 'H', 'S') if bool(certificates['fitted_'+r])])
        summaries.append(dict(branch=tag, h=h, block=str(arrays['block']), passed=passed))
        print(('CHECK ' if check else 'WRITE ')+key+' '+choice, flush=True)
    gates = []
    for tag in ('full', 'T2019'):
        for h in (1, 5, 22):
            rows = [r for r in summaries if r['branch'] == tag and r['h'] == h]
            quarters = [r for r in rows if 'Q' in r['block']]
            outer = [r for r in rows if 'Q' not in r['block']]
            wins = sum(r['passed'] for r in quarters)
            gates.append(dict(branch=tag, h=h, quarters=wins, total=len(quarters), outer=outer[0]['passed'],
                              passed=4*wins >= 3*len(quarters) and outer[0]['passed']))
    payload = dict(scope='A1_HEAD_NO_QUALITY', permit=permit, arrays=manifest, gates=gates,
                   passed=len(manifest) == 54 and all(r['passed'] for r in gates), current_Y_reads=0,
                   quality=0, final=0)
    raw = (json.dumps(payload, indent=2, sort_keys=True)+'\n').encode()
    if check:
        if (OUT/'manifest.json').read_bytes() != raw:
            raise ValueError('A1_HEAD_MANIFEST_CHANGED')
    else:
        with (OUT/'manifest.json').open('xb') as stream:
            stream.write(raw)
    print(f"ACTUAL SUPPORT {sum(r['passed'] for r in gates)}/6; no scoring", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ('preflight', 'run', 'check'):
        modes.add_argument('--'+name, action='store_true')
    args = parser.parse_args()
    if args.preflight:
        preflight(__file__)
        print('PASS A1 HEAD gate; no label/array readers invoked')
    else:
        run(args.check)
