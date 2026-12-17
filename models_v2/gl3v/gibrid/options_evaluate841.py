"""Root-released exact24/1296 DEV scorer. No significance/final/OOS route."""
from hashlib import sha256
import argparse
import json
from .options_quality_guard841 import OUT, preflight

COUNTER_BEFORE = 227246
LEDGER_PLANNED = 1296


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()+b'\n'


def run(check=False):
    permit, heads, identity, lineage = preflight(__file__)
    if check:
        if not (OUT/'QUALITY_RECEIPT.json').exists():
            raise ValueError('OPTIONS841_NO_COMPLETE_QUALITY_RELEASE')
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        if any(OUT.iterdir()):
            raise ValueError('PRESERVE_OPTIONS841_QUALITY_PREVIOUS_ATTEMPT')
    intent = canonical(dict(scope='OPTIONS841_DEV_QUALITY_ONLY', permit=permit,
        counter_before=COUNTER_BEFORE, ledger_planned=LEDGER_PLANNED,
        significance_allowed=False, final_allowed=False))
    if check:
        if (OUT/'RUN_INTENT.json').read_bytes() != intent:
            raise ValueError('OPTIONS841_QUALITY_INTENT_CHANGED')
    else:
        with (OUT/'RUN_INTENT.json').open('xb') as stream:
            stream.write(intent)
    import numpy as np
    import pandas as pd
    from .screen591 import source
    from . import pair591 as p, options_quality_math841 as math, options_quality_io841 as io
    frames = {tag: source(f'{year}-12-31') for tag, year in (('full', 2016), ('T2019', 2018))}
    tables, days, supports = dict(ledger=[], groups=[]), [], []
    exposure_path = OUT/'EXPOSURE.jsonl'
    with exposure_path.open('rb' if check else 'xb') as exposure:
        for number, key in enumerate(sorted(heads), 1):
            tag, block, h_text = key.split('_'); h = int(h_text)
            names, s, y, forecasts = io.load(key, identity['arrays'][key], heads[key], lineage['records'][key], identity['old840_exposure'][key])
            t = p.query(frames[tag], s, list(names))['t']
            hashes = {k: sha256(np.ascontiguousarray(v, dtype='<f8').tobytes()).hexdigest()
                      for k, v in forecasts.items()}
            row = canonical(dict(key=key, ledger_rows=24, counter_after=COUNTER_BEFORE+24*number,
                labels_sha256=sha256(np.ascontiguousarray(y, dtype='<f8').tobytes()).hexdigest(),
                forecasts_sha256=hashes, rules=list(math.RULES)))
            if check:
                if exposure.readline() != row:
                    raise ValueError('OPTIONS841_QUALITY_EXPOSURE_REPLAY_CHANGED')
            else:
                exposure.write(row); exposure.flush()
                __import__('os').fsync(exposure.fileno())
            local, daily, checked_hashes = math.score(names, s, 'Q' not in block, y, forecasts, t)
            if hashes != checked_hashes:
                raise ValueError('OPTIONS841_QUALITY_EXPOSURE_INPUT_MISMATCH')
            context = dict(branch=tag, block=block, h=h)
            for name in tables:
                tables[name].extend(dict(**context, **r) for r in local[name])
            days.extend(dict(**context, **r) for r in daily)
            supports.append(dict(**context, active=heads[key]['actual_support']))
            print(('CHECK ' if check else 'SCORE ')+key, flush=True)
        if check and exposure.readline():
            raise ValueError('OPTIONS841_EXTRA_QUALITY_EXPOSURE_ROWS')
    result = {k: pd.DataFrame(v) for k, v in tables.items()}
    result['days'] = pd.DataFrame(days)
    result['decision'] = math.decisions(result['ledger'], result['groups'], pd.DataFrame(supports))
    if len(result['ledger']) != LEDGER_PLANNED or len(result['decision']) != 6:
        raise ValueError('OPTIONS841_EXACT1296_LEDGER6_DECISIONS')
    output_hashes = {}
    for name, table in result.items():
        raw, path = table.to_csv(index=False).encode(), OUT/(name+'.csv')
        if check:
            if path.read_bytes() != raw:
                raise ValueError('OPTIONS841_QUALITY_TABLE_REPLAY_DIFFERS:'+name)
        else:
            with path.open('xb') as stream:
                stream.write(raw)
        output_hashes[path.name] = sha256(raw).hexdigest()
    receipt = canonical(dict(scope='OPTIONS841_DEV_QUALITY_ONLY', permit=permit,
        counter_before=COUNTER_BEFORE, ledger_rows=LEDGER_PLANNED, counter_after=COUNTER_BEFORE+LEDGER_PLANNED,
        outputs_sha256=output_hashes, exposure_sha256=sha256(exposure_path.read_bytes()).hexdigest(),
        passed=int(result['decision'].passed.sum()), significance_computed=0, final_panels_read=0))
    if check:
        if (OUT/'QUALITY_RECEIPT.json').read_bytes() != receipt:
            raise ValueError('OPTIONS841_QUALITY_RECEIPT_REPLAY_CHANGED')
    else:
        with (OUT/'QUALITY_RECEIPT.json').open('xb') as stream:
            stream.write(receipt)
    print(f"ADMISSION {int(result['decision'].passed.sum())}/6;1296ledger; no significance/final/test2019/OOS", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('preflight', 'release', 'check'):
        mode.add_argument('--'+name, action='store_true')
    args = parser.parse_args()
    if args.preflight:
        preflight(__file__)
        print('PASS QUALITY gate; no forecast/target arrays decoded')
    else:
        run(args.check)
