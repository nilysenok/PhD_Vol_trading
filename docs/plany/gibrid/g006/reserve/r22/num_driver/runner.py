"""Single executable route; history is denied without separate signed admission."""
import argparse,gzip,json,hashlib,time,resource,sys,traceback,subprocess
from datetime import date,timedelta,datetime,timezone
from pathlib import Path
from bootstrap import HERE,ROOT,PREP,canonical,digest,prep_metadata,verify_code,read
from sinks import LegacySink,Tables,resume_blocks,capacity
from history_flow_opt import HistoricalFlow
from flow import NumericalFlow
from fixtures import synthetic_source,source_admission


def gate(mode,run_id,code_sha,inputs_sha,admission=None,admission_sha=None):
    if mode=='synthetic':
        assert run_id.startswith('SYNTHETIC_');return
    assert run_id.startswith('RUN_') and admission is not None and admission_sha is not None
    path=Path(admission);assert path.parent==HERE and path.name.startswith('ADMISSION_')
    raw=read(path,HERE);assert hashlib.sha256(raw).hexdigest()==admission_sha
    a=json.loads(raw)
    assert a=={'status':'ALLOW_R22_NUM_DRIVER_S','code_sha256':code_sha,'inputs_sha256':inputs_sha,
               'stage':'S_NUM_TECHNICAL_ONLY','source_scope':'S01_2014_2016_AND_2014_2018','run_id':run_id}

def old_inputs(mode,baseline):
    if mode=='synthetic':
        o=json.loads(baseline.read_bytes())
        return {tuple(r['key']):r['old_sha256'] for r in o['objects']}, {tuple(r['key']):r['logical_sha256'] for r in o['streams']}
    lock,objects,streams=prep_metadata()
    return {tuple(r['key']):r['old_sha256'] for r in map(json.loads,gzip.decompress(objects).splitlines())}, {
        (r['kind'],r['branch'],r['block']):r['logical_sha256'] for r in map(json.loads,gzip.decompress(streams).splitlines())}

def baseline(path):
    assert not path.exists()
    source,signature=synthetic_source();sigsha=digest(source.evidence)
    (HERE/'SYNTHETIC_PREFIX_SEAL.json').write_bytes(canonical(signature))
    source_admission(source,sigsha)
    sink=LegacySink();flow=HistoricalFlow(source,'E2016',sink)
    seal=flow.run(date(2015,1,1),date(2015,4,2))
    value={'prefix_sha256':digest(signature),
           'objects':[{'key':list(k),'old_sha256':v} for k,v in sorted(sink.objects.items())],
           'streams':[{'key':[r['kind'],r['branch'],r['block']],'logical_sha256':r['logical_sha256']} for r in seal['streams']]}
    path.write_bytes(canonical(value));return signature

def run(args):
    repo=ROOT.parents[5]
    assert repo.name=='PhD_Vol_trading_gl3v_gibrid'
    assert subprocess.run(['git','branch','--show-current'],cwd=repo,capture_output=True,text=True,check=True).stdout.strip()=='gl3-v-gibrid'
    code=verify_code(Path(args.code_lock),args.code_sha)
    assert Path(args.input_lock).parent==HERE and Path(args.input_lock).name=='INPUT_LOCK.json'
    raw=read(Path(args.input_lock),HERE);assert hashlib.sha256(raw).hexdigest()==args.input_sha
    gate(args.mode,args.run_id,args.code_sha,args.input_sha,args.admission,args.admission_sha)
    inputs=json.loads(raw)
    assert digest(inputs['official_blocks'])==code['official_blocks_sha256']
    previous=None if args.resume is None else resume_blocks(args.resume,args.resume_sha,args.code_sha,args.input_sha)
    tables=Tables(HERE/args.run_id,args.code_sha,args.input_sha,previous)
    start=time.perf_counter();cpu=time.process_time();report=dict(E_opened=0,historical_source_opened=0,mode=args.mode)
    try:
        baseline_path=HERE/'SYNTHETIC_OLD_SHA_BASELINE.json'
        if args.mode=='synthetic':
            if not baseline_path.exists():
                baseline(baseline_path)
                (HERE/'SYNTHETIC_OLD_SHA_BASELINE_SEAL.json').write_bytes(canonical({'sha256':hashlib.sha256(baseline_path.read_bytes()).hexdigest()}))
            else:
                seal=json.loads((HERE/'SYNTHETIC_OLD_SHA_BASELINE_SEAL.json').read_bytes())
                assert hashlib.sha256(baseline_path.read_bytes()).hexdigest()==seal['sha256']
        objects,streams=old_inputs(args.mode,baseline_path)
        readiness=[];clock_checks=[]
        for branch in (['E2016'] if args.mode=='synthetic' else ['E2016','E2018']):
            if args.mode=='synthetic':
                source,signature=synthetic_source()
                expected=json.loads((HERE/'SYNTHETIC_PREFIX_SEAL.json').read_bytes())
                assert signature==expected;source_admission(source,digest(expected['evidence']))
                until=date(2015,4,2)
            else:
                from adapter import load_history
                def first_open(details):
                    capacity(4096)
                    event=dict(details,status='READ_STARTED',time=datetime.now(timezone.utc).isoformat(),E_opened=0)
                    (tables.folder/('FIRST_SOURCE_OPEN_'+branch+'.json')).write_bytes(canonical(event))
                    report['historical_source_opened']+=1
                source=load_history(branch,on_open=first_open);until=date(int(branch[1:])+1,1,1)
            scope={k:v for k,v in objects.items() if k[0]==branch}
            old_streams={k:v for k,v in streams.items() if k[1]==branch}
            sink=LegacySink(scope,old_streams,'fixture' if args.mode=='synthetic' else 'history')
            flow=NumericalFlow(source,branch,sink,tables)
            flow.run(date(2015,1,1),until)
            expected_days=[date(2014,1,1)+timedelta(days=i) for i in range((until-date(2014,1,1)).days)]
            assert source.calls==expected_days,'civil receipt sequence changed'
            clock_checks.append({'branch':branch,'first':source.calls[0].isoformat(),'last':source.calls[-1].isoformat(),'receipts':len(source.calls),'old_objects_verified':len(sink.seen)})
            readiness+=flow.verified_dates
        if args.mode=='synthetic':
            assert any(all(r.values()) for _,r in readiness),'no fully ready day'
            assert any(not any(r.values()) for _,r in readiness),'no cold day'
        report.update(status='PASS_NUM_DRIVER',blocks=tables.blocks,clock_checks=clock_checks,
                      checked_dates=len(readiness),ready_days=sum(all(r.values()) for _,r in readiness),
                      cold_days=sum(not any(r.values()) for _,r in readiness))
    except BaseException as e:
        tables.stop(e);report.update(status='STOP',type=type(e).__name__,reason=str(e))
        (tables.folder/'FIRST_STOP.txt').write_text(traceback.format_exc());raise
    finally:
        report.update(cpu_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-start,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
        (tables.folder/'PROTOCOL.json').write_bytes(canonical(report))
    print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['synthetic','history'],required=True)
    for key in ('run-id','code-lock','code-sha','input-lock','input-sha'):p.add_argument('--'+key,required=True)
    for key in ('admission','admission-sha','resume','resume-sha'):p.add_argument('--'+key)
    run(p.parse_args())
if __name__=='__main__':main()
