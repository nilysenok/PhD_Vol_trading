"""Generate and validate the two C131 books on a fully isolated, generated source package."""
import importlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import traceback

import pandas as pd

from envelope import TEMP, HERE, ROLES, KRUGI, SYMBOLS, require, sha
from forecast import journal, GIB
from rupture import room
from r_inputs import (DIAP, REF, authenticate, recover_inputs, fingerprints, signed, PINS)
from fixture import place, reference
from witness import encode, time_hashes
from c105_savedrates import KEYS
from publication import (Session, WaveBudget, ALL, saved, analyse, read_analysis, binding)
from c104_artifacts import canonical, directory_sync
from c104_provenance import source_closure
from c131_budget import parse_entry, checked_bytes
from c131_compare import compare_views, compare_analysis, nested, compare_table
from c131_generated import _descriptors
from c131_generated_proof import versions
from c131_stage import packed
from c109_inputs import verify_input_proof
from c110_provenance import contracts

PIN = HERE/'limit02.jsonl'
REF_TABLES = 'positions dni trades rate best5_selected best5_ranking best5_reduced_days orders ledger decisions events evening crossings'.split()


def context():
    value = versions()
    paths = [HERE/name for name in ('bridge.py','fixture.py','publication.py','r_inputs.py',
             'envelope.py','forecast.py','rupture.py','admission.py','test_bridge.py','test_guards.py','check.py',
             'acceptance.py','reconcile.py','step_projection.py','witness.py','ENTRY.md','LIMITS.md','LIMITS2.md','crash01.jsonl','limit02.jsonl')]
    paths += [HERE.parents[1]/'R_1734_01.jsonl', HERE.parents[1]/'R_INPUTS.md',HERE.parents[1]/'R_RESTORE.md',HERE.parents[1]/'S5/s6_load_audit.py',
              HERE.parents[1]/'S5/S6_LOAD.md']
    paths += [KRUGI/(m+'.py') for m in ['c118_pipeline','c118_independent_pipeline','c118_store',
              'c124_reference','s5_1734_r_independent_inputs','c105_savedrates','c105_inputs','c110_stage']]
    paths += list(contracts())
    paths += list((DIAP/'scripts/diap').glob('c_*.py'))
    paths += [KRUGI/'revision_ideas_decision.md',KRUGI/'c131_card_review.md']
    files = source_closure(paths,[KRUGI,DIAP/'scripts/diap',HERE,DIAP/'tests/diap'])
    value['extra'] = {str(f):sha(checked_bytes(f)) for f in files}
    value['interpreter'] = sys.executable
    value['packages'] = {}
    for name in ('numpy','pandas','pyarrow','numba','llvmlite'):
        lib = importlib.import_module(name)
        value['packages'][name] = [lib.__version__,lib.__file__]
    return value


def reference_check(current, path, role, pins, descriptors):
    proof, _, folder, seal = authenticate(path,role,pins)
    require(proof['control_descriptors']==descriptors,'C118 descriptor mismatch')
    old = parse_entry(signed(path/folder/'manifest.json',seal))['views']['primary']
    new = current[ALL[1]]['primary']
    stats = dict(tables=0,rows=0,max_abs=0.)
    nested({k:v for k,v in old['metrics'].items() if k!='primary_screen'},new['metrics'],'REF metrics',stats)
    for key in ('input_arrays','input_bar_inventory','source_digest','rate_view_id','rate_view_proof',
                'rate_evidence_schema','policy_years','offset'):
        nested(old['metadata'][key],new['metadata'][key],key,stats,True)
    confirmed = {}
    generated = tuple(pins)!=tuple(PINS[role])
    require(generated==(proof.get('synthetic') is True),'C118 reference mode')
    for name in REF_TABLES+['c105_'+k for k in KEYS]:
        record = old['artifacts'][name]
        now = new['tables'][name]
        raw = encode(now,record,name,folder)
        if generated:
            require(raw==signed(path/record['path'],record['sha256']),'synthetic original bytes '+name)
        past = pd.read_parquet(io.BytesIO(raw))
        require(list(past)==record['columns'] and list(map(str,past.dtypes))==record['dtypes']
                and len(past)==len(now),'past table readback '+name)
        confirmed[name] = sha(raw)
        if name in REF_TABLES:
            compare_table(past,now,[],name,stats,exact=name=='positions')
        else:
            pd.testing.assert_frame_equal(past,now,check_exact=True)
    stats.update(witness=confirmed,synthetic_originals=generated)
    book = new['tables']
    # Decide solely from selected evidence, not from either implementation's entry routine.
    orders = book['orders']
    buys = 0
    horizon = book['positions'].vremya.max()+pd.Timedelta(minutes=10)
    for ticker,part in orders.groupby('ticker'):
        series = book['positions'].loc[book['positions'].ticker==ticker].reset_index(drop=True)
        ts = pd.DatetimeIndex(series.vremya)
        for order in part.itertuples():
            d = ts[order.bar].normalize()
            opening = d+pd.Timedelta(hours=18,minutes=20)
            close = d+pd.Timedelta(hours=19)
            require(ts[order.bar]==d+pd.Timedelta(hours=17,minutes=40),'REF anchor')
            first = ts.searchsorted(opening)
            if first==len(ts) or ts[first]>=close:
                first = -1
                status = 'pending' if horizon<close else 'expired'
            else:
                status = 'div' if series.zapret_div.iat[first] else 'filled'
            require(order.open_bar==first and order.status==status,'REF first own opening')
            buys += int(status=='filled')
    return dict(stats,orders=len(orders),filled=buys,manifest=seal)


def dispatch(session, views, descriptors, seal, bound, emit):
    role = session.role
    if session.kind=='R':
        require(bound.get('approved')==role and bound.get('source_pins')==list(PINS[role]),
                'R approval missing')
    source = dict(run_id=session.uid,role=role,manifest=seal,**bound)
    session.record_inputs(source)
    lib = importlib.import_module('c131_'+('independent_' if role==ROLES[1] else '')+'pipeline')
    ops = lib.callbacks(*views[:3],descriptors)
    require(tuple(ops)==ALL,'callback order')
    for name,op in ops.items():
        def wrapped():
            emit('CALL',role=role,start=session.starts[-1],registry=session.prefix[session.registry])
            return op()
        session.attempt(name,wrapped,lib.score_result)
    require(fingerprints(views)==bound['inputs'],'input mutation')
    session.finish()


def complete(budget,kind,role,emit):
    analyse(budget,kind,role)
    require(not budget.due,'incomplete forecast table set')
    budget.check()
    tree = budget._tree()
    files = {str(p.relative_to(budget.root)):rec[2] for p,rec in tree.items() if rec[2] is not None}
    require(len([p for p in files if p.endswith('.parquet')])==232,'table total')
    bind = binding(budget.root)
    emit('PUBLISHED',role=role,charged=budget.charged,logical=budget.logical,
         counted=budget.observed,files=files,binding=bind)
    return bind


def compare_pair(root,kind,refs,pins,descriptors,emit):
    roots = root if isinstance(root,dict) else {r:root/r for r in ROLES}
    books = [saved(roots[r],r,kind) for r in ROLES]
    for role,book in zip(ROLES,books):
        for views in book.values():
            for view in views.values():
                t = view['tables']
                time_hashes(t['positions'],view['metadata']['input_arrays']['frames'])
                verify_input_proof(t['positions'],view['metadata']['input_arrays'],
                                   rates=t['rate'],calendar=t['source_calendar'])
        result = reference_check(book,refs[role],role,pins[role],descriptors)
        emit('REFERENCE',role=role,**result)
    report = compare_views(*books)
    analyses = [read_analysis(roots[r],kind,r) for r in ROLES]
    metrics = compare_analysis(*analyses)
    require(report['tables']==217 and metrics['tables']==15 and metrics['gates']==87,'comparison total')
    emit('MATCH',books=report,analysis=metrics)


def run(kind,dest):
    require(kind in ('cash','positive') and dest.parent==HERE and dest.suffix=='.jsonl','generated only')
    start = time.monotonic()
    with dest.open('xb') as f:
        emit = journal(f)
        emit('START',scope='generated',kind=kind)
        try:
            before = context()
            emit('FROZEN',context=before)
            require(room(TEMP)>=4*GIB,'space for fixtures and both trees')
            root = Path(tempfile.mkdtemp(prefix='bridge-',dir=TEMP))
            directory_sync(TEMP)
            emit('FIXTURES',root=str(root))
            base = root/'generated'
            panel,aux = place(base,kind)
            aux_pins = [sha(checked_bytes(base/'1734'/k)) for k in ('inputs.json','selected/manifest.json')]
            pins,refs = {},{}
            for role in ROLES:
                emit('SETUP_START',role=role,name=REF)
                pins[role] = reference(base,role,panel,aux)
                refs[role] = base/role
                emit('SETUP_DONE',role=role,pins=pins[role])
            for role in ROLES:
                target = root/role
                require(room(root)>=(3 if role==ROLES[0] else 2)*GIB,'reserve')
                target.mkdir()
                directory_sync(root)
                b = WaveBudget(target,role,PIN)
                meta = dict(role=role,kind=kind,synthetic=True,source_pins=pins[role],aux_pins=aux_pins,
                            context_sha=sha(packed(before)),descriptors=_descriptors())
                sess = Session(b,meta)
                try:
                    emit('BOOT',role=role,run=sess.uid,boot=sha(checked_bytes(sess.boot)))
                    views,fx,seal = recover_inputs(base,role,pins[role],aux_pins)
                    dispatch(sess,views,_descriptors(),seal,dict(inputs=fx),emit)
                except BaseException as e:
                    sess.aborted(e)
                    raise
                del views
                complete(b,kind,role,emit)
            compare_pair(root,kind,refs,pins,_descriptors(),emit)
            require(context()==before,'changed source')
            emit('PASS',elapsed=time.monotonic()-start,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 context_sha=sha(packed(before)))
        except BaseException as e:
            emit('INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',error=repr(e),
                 trace=traceback.format_exc()[-1600:])
            raise


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]).absolute())
