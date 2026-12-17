"""Technical math recovery of exact54 fixed diagnostics under SAME QUALITY."""
import argparse
from .guard import OUT, preflight


def run(check=False):
    evidence, heads, processes, references, native, exposure = preflight(__file__)
    native_records = {r['key']: r for r in native['records']}
    if set(native_records) != set(heads) or len(native_records) != 54:
        raise ValueError('A1_DEEP_EXACT54_NATIVE')
    if check:
        if not (OUT/'DEEP_RECEIPT.json').exists():
            raise ValueError('A1_DEEP_NO_COMPLETE_PREVIOUS_RUN')
    else:
        OUT.mkdir(exist_ok=True)
        if any(OUT.iterdir()):
            raise ValueError('PRESERVE_A1_DEEP_PREVIOUS_ATTEMPT')
    from ..deep_840_A1.output import store, combine
    from ..deep_840_A1.io import load
    from .block import analyze_block
    store(OUT/'RUN_INTENT.json', evidence, check)
    outputs, results = {}, {}
    for key in sorted(heads):
        quote, head, y, v = load(key, processes[key], heads[key], references[key], native_records[key], exposure[key])
        result = analyze_block(quote, head, y, v)
        result['context'] = dict(key=key, process_sha256=processes[key]['sha256'],
            head_sha256=heads[key]['sha256'], native_sha256=native_records[key]['sha256'],
            quality_labels_sha256=exposure[key]['labels_sha256'],
            quality_forecasts_sha256=exposure[key]['forecasts_sha256'])
        outputs[key+'.json'] = store(OUT/(key+'.json'), result, check)
        # Keep only cross-block summaries, not all per-cell diagnostics in memory.
        results[key] = dict(contrasts={name: {k: row[k] for k in
            ('transfer_rows', 'concentration', 'event_records')} for name, row in result['contrasts'].items()})
        print(('CHECK ' if check else 'DEEP ')+key, flush=True)
    outputs['summary.json'] = store(OUT/'summary.json', combine(results), check)
    receipt = dict(scope='A1_FIXED_DEEP_DIAGNOSTICS_ONLY', evidence=evidence,
        keys=sorted(heads), files=54, outputs_sha256=outputs, fits=0, new_forecasts=0,
        additional_quality_candidates=0, significance_computed=0,
        final_panels_read=0, source_model_admission=False, final_admission=False)
    store(OUT/'DEEP_RECEIPT.json', receipt, check)
    if {p.name for p in OUT.iterdir()} != set(outputs)|{'RUN_INTENT.json', 'DEEP_RECEIPT.json'}:
        raise ValueError('A1_DEEP_UNEXPECTED_OUTPUT_FILES')
    print('PASS 54 fixed deep blocks; no new fit/candidate/significance/final', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ('preflight', 'release', 'check'):
        mode.add_argument('--'+option, action='store_true')
    args = parser.parse_args()
    if args.preflight:
        preflight(__file__)
        print('PASS SAME QUALITY/deep gate; no forecast/target arrays decoded')
    else:
        run(args.check)
