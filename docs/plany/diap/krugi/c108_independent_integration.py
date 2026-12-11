"""One serial fake BOTH-role14-view wave; no history/fit mocks, durable evidence."""
import gc
import hashlib
import json
from pathlib import Path
import resource
import time
from c108_independent_fixtures import callbacks,positive_market,market_hash
from c108_independent_proof import fingerprint
from c108_independent_saved import write_run,verify_run
from c108_independent_pipeline import central_result as own_pipeline
from c108_independent_compare import compare
from c108_independent_archive import iter_saved_views


def activation(root):
    result={}
    for (name,key),view in iter_saved_views(root):
        if name.startswith('control_'):
            continue
        t=view['tables'];fits=t['model_fits'];ledger=t['ledger'];p=t['paper_campaigns']
        result[name]=dict(closed_papers=int((p.status=='closed').sum()),
            nodes=len(t['continuation_nodes']),entries=int((ledger.reason=='entry').sum()),
            learned_exits=int((ledger.reason=='continuation').sum()),
            support={r['head']:int(r.n) for _,r in fits.iterrows()},
            stages={r['head']:len(json.loads(r.model_json)['trees']) for _,r in fits.iterrows() if r.valid},
            all_heads_valid=bool(fits.valid.all()))
    return result


def produce(root):
    from c108_pipeline import central_result as author_pipeline
    from c108_stage import run_stage
    from c108_reproduce import verify_artifacts
    from c104_provenance import target_snapshot
    root=Path(root);before=fingerprint();started=time.monotonic()
    fixture_sha={k:market_hash(positive_market(k=='recovery')) for k in ('recovery','accept')}
    provenance=dict(synthetic=True,round='C108',scope='experimental_synthetic_only',
        structural_admissibility='NO_GO',real_history_permission=False,
        target_csv=target_snapshot(Path(__file__).resolve().parents[4]/'docs/plany/diap/celi_chestnyj.csv'))
    author=root/'author';own=root/'independent'
    run_stage(author,callbacks(author_pipeline,positive=True),provenance)
    author_checked=verify_artifacts(author);gc.collect()
    own_checked=write_run(callbacks(own_pipeline,positive=True),own,provenance);gc.collect()
    compared=compare(own,author);active=activation(own)
    after=fingerprint()
    if before!=after:
        raise ValueError('source/contract/environment changed during serial synthetic wave')
    report=dict(status='PASS',scope='experimental_synthetic_only',structural_admissibility='NO_GO',
        real_history_permission=False,historical_callbacks=0,callbacks_per_role=8,views_per_role=14,
        fixture_sha256=fixture_sha,activation=active,comparison=compared,
        author_saved=author_checked,own_saved_status=own_checked['status'],
        before_after_unchanged=True,source_bundle_sha256=hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest(),
        elapsed_seconds=time.monotonic()-started,peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        shared_boundaries=['c103_inputs.normalize/standard_days; own metrics copied frozen independent107',
            'explicit injected cash controls; lifecycle/control-view money tested, legacy E not exercised'])
    (root/'activation.json').write_text(json.dumps(report,sort_keys=True,default=str)+'\n')
    return dict(author=author,own=own,report=report)
