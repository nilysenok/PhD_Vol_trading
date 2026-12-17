"""Independent dated production-router DEV parity; no quality/final scoring."""
from pathlib import Path
import argparse,json
from .actual_guard import authorize,HERE,DOC,digest


def run(args):
    permit,manifest,left,right,coverage,oldproof=authorize(args)
    import numpy as np
    import pandas as pd
    from .actual_compare import close,forecast,teachers,state
    from .actual_clock import clock
    from .actual_cache import CachedArrays
    from ..civil_provider_dev_review.raw_check import physical
    primary=DOC/'data';oracle=HERE.parent/'civil_provider_dev/data'
    frames={tag:pd.read_parquet(coverage['source_path'],columns=['ticker','date','rv','jump'],
        filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(end))]).sort_values(['ticker','date'])
        for tag,end in [('full','2016-12-31'),('T2019','2018-12-31')]}
    cache={};qcounts={'full':{},'T2019':{}}
    for key in sorted(left):
        tag,block,h=key.split('_')
        with np.load(primary/(key+'.npz'),allow_pickle=False) as a:
            cache[tag,block,int(h)]={name:a[name] for name in ('s','XP','O','T0','R','z16','z19')}
    counts=dict(files=0,forecast_matrices=0,forecast_values=0,bitwise_matrices=0,physical_label_cases=0,state_checks=0,teacher_rows=0)
    maximum=relative=0.;artifacts=[]
    for key in sorted(left):
        tag,block,hs=key.split('_');h=int(hs)
        with np.load(primary/(key+'.npz'),allow_pickle=False) as loaded_a,np.load(oracle/(key+'.npz'),allow_pickle=False) as loaded_b:
            a,b=CachedArrays(loaded_a),CachedArrays(loaded_b)
            for name in ('tag','block','names','s','h','cut','end'):close(a[name],b[name],0)
            assert str(a['availability_policy'])=='DATED_DAILYBAR_REPLAY_V1' and len(a['names'])==17
            physical(frames[tag],a,h);counts['physical_label_cases']+=1
            for name in ('B','XP','T0','L_J'):
                absolute,rel=forecast(a[name],b[name]);maximum=max(maximum,absolute);relative=max(relative,rel)
                counts['forecast_matrices']+=1;counts['forecast_values']+=a[name].size
                counts['bitwise_matrices']+=int(a[name].dtype==b[name].dtype and a[name].tobytes()==b[name].tobytes())
                for row,value in ((left[key],a[name]),(right[key],b[name])):
                    descriptor=row['forecasts'][name];assert descriptor['shape']==list(value.shape)
                    from hashlib import sha256
                    assert descriptor['sha256']==sha256(np.ascontiguousarray(value,dtype='<f8').tobytes()).hexdigest()
            for name in ('O','R','z16','z19','ready16','ready19','mask16','mask19'):close(a[name],b[name])
            for name in sorted(set(a.files)|set(b.files)):
                if name.startswith(('fit16_','fit19_')):
                    assert name in a.files and name in b.files;close(a[name],b[name])
            state(a,b);counts['state_checks']+=17
            counts['teacher_rows']+=teachers(frames[tag],a,b,cache,tag,h)
            for period in pd.period_range(str(a['s'][0]),str(a['end']),freq='Q'):
                q=str(period);end=np.datetime64(period.end_time,'D')
                choose=(a['s']>=np.datetime64(period.start_time,'D'))&(a['s']<=end)
                qcounts[tag][q]=qcounts[tag].get(q,0)+int((a['mask19'][choose]&(a['v'][choose]<=end)).sum())
        counts['files']+=1;artifacts.append(dict(key=key,sha256=left[key]['sha256']))
        print('PASS independent production DEV '+key,flush=True)
    audits=[]
    universe=json.loads((DOC/'UNIVERSE.json').read_text());names=tuple(universe['names'])
    for branch in manifest['branches']:
        tag,end=branch['branch'],branch['endpoint']
        audit=json.loads((primary/(tag+'_clock_teacher_audit.json')).read_text())
        outcome=clock(frames[tag],names,tag,end,audit,qcounts[tag])
        days=(pd.Timestamp(end)-pd.Timestamp('2015-01-01')).days+1
        assert branch['request_count']==days*17*3
        audits.append(dict(branch=tag,request_count=branch['request_count'],**outcome))
    assert counts['files']==54 and counts['forecast_matrices']==216 and counts['forecast_values']==308040 and counts['state_checks']==918
    result=dict(passed=True,scope='PRODUCTION_DATED_ROUTER_DEV_PARITY_ONLY',**counts,max_abs=maximum,max_relative=relative,
        independent_raw_calendar=True,immutable_teacher_denominators=True,clocks=audits,
        raw_qualified_oracle_proof_sha256=oldproof,primary_manifest_sha256=args.manifest_sha256,
        existing_root_grant_sha256=args.grant_sha256,availability_policy='DATED_DAILYBAR_REPLAY_V1',
        historical_machine_ingestion_claim=False,all_civil_numeric_directly_compared=False,
        native_projection_only_numeric_comparison=True,oracle_as_input=False,metrics_computed=0,
        final_panels_read=0,source_model_admission=False,final_admission=False,artifacts=artifacts)
    target=HERE/'actual_validation.json'
    if args.check:assert json.loads(target.read_text())==result
    else:
        with target.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS independent production DEV54/216/308040 + datedclock/teachers; quality/final0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual-root-authorized',action='store_true')
    parser.add_argument('--manifest-sha256',default='');parser.add_argument('--grant-sha256',default='')
    parser.add_argument('--check',action='store_true')
    run(parser.parse_args())
