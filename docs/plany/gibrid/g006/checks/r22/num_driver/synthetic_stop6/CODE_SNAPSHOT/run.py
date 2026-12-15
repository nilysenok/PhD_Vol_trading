"""Executable own S-to-NUM route. Historical execution requires a later seal."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import resource
import time
import traceback
from bootstrap import HERE,R22,Stop,verify_prior,authorize_history,sha


def code_id():
    values={p.name:sha(p) for p in sorted(HERE.glob('*.py'))}
    values['PLAN.json']=sha(HERE/'PLAN.json')
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def new_output(path):
    from sink import DiskGuard
    path=Path(path).resolve()
    if HERE not in path.parents or path.exists():
        raise Stop('fresh own num_driver output required')
    DiskGuard(path).check(2*1024*1024)
    path.mkdir()
    snapshot=path/'CODE_SNAPSHOT';snapshot.mkdir()
    for source in HERE.glob('*.py'):
        (snapshot/source.name).write_bytes(source.read_bytes())
    return path


def write_objects(path,objects):
    from temporal import canonical
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as stream:
            for record in objects:
                stream.write(canonical(record))


def replay(out,branch,source,blocks,prefix_sha,registry,scope,resumed,stop_after):
    from observer import ObservedReplay
    from sink import NumericSink,guard_legacy,close_legacy_partial
    import numeric_verify
    bounds={b:(cut.isoformat(),stop.isoformat()) for b,cut,stop in blocks}
    inherited={b:p for (br,b),p in resumed.items() if br==branch}
    sink=NumericSink(out/'numeric'/branch,branch,prefix_sha,bounds,scope=='synthetic',code_id(),inherited)
    engine=ObservedReplay(out/'legacy_replay'/branch,branch,source,blocks,
        numeric_sink=sink,registry=registry,scope=scope,
        stop_after=stop_after.split(':',1)[1] if stop_after and stop_after.split(':',1)[0]==branch else None)
    guard_legacy(engine,sink.guard)
    try:
        result=engine.run()
    except BaseException:
        sink.stop()
        errors=close_legacy_partial(engine)
        (out/'PARTIAL_CLEANUP.json').write_text(json.dumps(dict(
            status='PARTIAL_HANDLES_CLOSED_NOT_A_COMPLETED_BLOCK',errors=errors),indent=2))
        raise
    checks=[]
    for block,_,_ in blocks:
        checks.append(numeric_verify.check(inherited.get(block,out/'numeric'/branch/block)))
    (out/f'RESUMED_CHECKS_{branch}.json').write_text(json.dumps(engine.resumed_checks,indent=2))
    (out/f'NUMERIC_CHECK_{branch}.json').write_text(json.dumps(checks,indent=2))
    return dict(branch=branch,source_receipts=len(source.receipts),
        counts=result['count'],numeric_checks=checks,closed_blocks=sorted(sink.closed))


def synthetic(out,plan,resumed,previous,stop_after):
    from temporal import ArtificialSource,BLOCKS,build_prefix
    from history_engine import CausalReplay
    from sink import DiskGuard,guard_legacy
    from registry import synthetic as make_registry
    if previous:
        reference=json.loads((Path(previous)/'INPUT_REFERENCE.json').read_text())
        origin=(HERE/reference['origin']).resolve()
        if HERE not in origin.parents or sha(origin/'OLD_INPUT_FREEZE.json')!=reference['old_freeze_sha256']:
            raise Stop('original artificial input reference differs')
        frozen=json.loads((origin/'OLD_INPUT_FREEZE.json').read_text())
        baseline=origin/'baseline_S'/'E2016'
        for name,value in frozen['baseline_files'].items():
            if sha(baseline/name)!=value:
                raise Stop('old artificial baseline changed')
        prefix=origin/'ARTIFICIAL_PREFIX.jsonl.gz';prefix_sha=frozen['prefix_sha256']
        original=None
        from registry import Registry,rows as registry_rows
        object_file=origin/'SYNTHETIC_OLD_OBJECTS.jsonl.gz'
        if sha(object_file)!=frozen['object_file_sha256']:
            raise Stop('original artificial object registry changed')
        objects=registry_rows(object_file)
        registry=Registry(objects,origin/'baseline_S',['E2016'],[('E2016',b) for b,_,_ in BLOCKS])
    else:
        prefix=out/'ARTIFICIAL_PREFIX.jsonl.gz';prefix_sha=build_prefix(prefix)
    (out/'ARTIFICIAL_PREFIX_FREEZE.json').write_text(json.dumps(dict(
        identity='NUM_DRIVER_SYN_001',sha256=prefix_sha,code_id=code_id(),
        blocks=[(b,c.isoformat(),s.isoformat()) for b,c,s in BLOCKS],E_openings=0),indent=2))
    if not previous:
        baseline=out/'baseline_S'/'E2016';baseline.parent.mkdir()
        original=ArtificialSource(prefix,prefix_sha)
        engine=CausalReplay(baseline,'E2016',original,BLOCKS)
        guard_legacy(engine,DiskGuard(out));engine.run()
        objects,registry=make_registry(baseline,'E2016',BLOCKS)
        write_objects(out/'SYNTHETIC_OLD_OBJECTS.jsonl.gz',objects)
        (out/'OLD_INPUT_FREEZE.json').write_text(json.dumps(dict(
            object_file_sha256=sha(out/'SYNTHETIC_OLD_OBJECTS.jsonl.gz'),
            prefix_sha256=prefix_sha,baseline_files={p.name:sha(p) for p in sorted(baseline.iterdir()) if p.is_file()},
            code_id=code_id(),status='PINNED_BEFORE_NUMERICAL_REPLAY'),indent=2))
        reference=dict(origin=str(out.relative_to(HERE)),old_freeze_sha256=sha(out/'OLD_INPUT_FREEZE.json'))
    (out/'INPUT_REFERENCE.json').write_text(json.dumps(reference,indent=2))
    second=ArtificialSource(prefix,prefix_sha)
    result=replay(out,'E2016',second,BLOCKS,prefix_sha,registry,'synthetic',resumed,stop_after)
    if original is not None and original.receipts!=second.receipts:
        raise Stop('temporal input receipts changed')
    if result['counts']['active_D']<1 or result['counts']['active_S']<1:
        raise Stop('no fully ready day in artificial route')
    return dict(mode='synthetic',results=[result],old_certificate_SHA_matched=len(registry.certificates),
        prefix_receipts_exact=original is not None,prefix_reused_from_verified_reference=original is None,
        history_executed=False,E_openings=0)


def historical(out,plan,authorization,resumed,stop_after):
    from datetime import date
    from registry import historical as fixed_registry
    from history_source import verified_load
    objects,registry=fixed_registry(plan)
    write_objects(out/'FIXED_OLD_OBJECTS.jsonl.gz',objects)
    sources,signatures=verified_load()  # First actual source access, after gate only.
    (out/'VERIFIED_SOURCE_SIGNATURES.json').write_text(json.dumps(signatures,indent=2))
    results=[]
    for i,branch in enumerate(['E2016','E2018']):
        blocks=[(r['block'],date.fromisoformat(r['cut']),date.fromisoformat(r['stop'])) for r in plan['official_blocks'] if r['branch']==branch]
        results.append(replay(out,branch,sources[branch],blocks,plan['source_common_SHA'][i],registry,'historical_authorized',resumed,stop_after))
    return dict(mode='historical_authorized',authorization=authorization,results=results,
                old_certificate_SHA_matched=len(registry.certificates),E_openings=0)


def run(mode,path,authorization_sha=None,resume_from=None,resume_through=None,stop_after=None):
    plan=verify_prior()
    valid={r['branch']+':'+r['block'] for r in plan['official_blocks']}
    if any(v is not None and v not in valid for v in [resume_through,stop_after]):
        raise Stop('boundary must be an official branch:block identifier')
    authorization=authorize_history(authorization_sha) if mode=='historical' else None
    from resume import load
    resumed=load(resume_from,code_id(),resume_through)
    # No historical code is called merely by selecting or validating the CLI.
    out=new_output(path);wall=time.monotonic();cpu=time.process_time()
    (out/'COMMAND.json').write_text(json.dumps(dict(mode=mode,code_id=code_id(),
        authorization_sha256=authorization_sha,E_allowed=False),indent=2))
    (out/'RESUMED_BLOCKS.json').write_text(json.dumps([dict(branch=br,block=b,
        path=str(p.relative_to(HERE)),manifest_sha256=sha(p/'manifest.json')) for (br,b),p in resumed.items()],indent=2))
    try:
        result=synthetic(out,plan,resumed,resume_from,stop_after) if mode=='synthetic' else historical(out,plan,authorization,resumed,stop_after)
        result.update(cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
            peak_rss_platform=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            bytes=sum(p.stat().st_size for p in out.rglob('*') if p.is_file()))
        (out/'RESULT.json').write_text(json.dumps(result,indent=2))
        (out/'FREEZE.json').write_text(json.dumps(dict(status='OWN_DRIVER_RUN_SEALED',
            files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}),indent=2))
        print(json.dumps({k:v for k,v in result.items() if k!='results'},indent=2))
        return result
    except BaseException:
        (out/'STOP_INITIAL.txt').write_text(traceback.format_exc())
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['synthetic','historical'],required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--authorization-sha')
    parser.add_argument('--resume-from');parser.add_argument('--resume-through');parser.add_argument('--stop-after-block')
    args=parser.parse_args();run(args.mode,args.out,args.authorization_sha,args.resume_from,args.resume_through,args.stop_after_block)
