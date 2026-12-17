"""Independent A1 process replay. Default closed; uses the existing root grant."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from .process_guard import authorize,ROOT,digest,payload_fields

NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
OUT=ROOT/'early_840_A1_inputs'
DOC=Path(__file__).resolve().parent


def run(args):
    permit,manifest,native_rows=authorize(args,__file__)
    import numpy as np
    import pandas as pd
    from . import process_reference as process,bank_reference as bank,process_compare as check,native_clock
    from models_v2.gl3v.gibrid.own_lj_io import packet
    reports=[];summaries=[];physical=0
    for tag,year in (('full',2016),('T2019',2018)):
        frame=pd.read_parquet(permit['source_path'],columns=['date','ticker','rv'],
            filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<',pd.Timestamp(f'{year+1}-01-01'))])
        rows=sorted((str(row.date.date()),str(row.ticker)) for row in frame.itertuples(index=False))
        raw=''.join(d+','+name+'\n' for d,name in rows).encode()
        assert len(rows)==len(set(rows))==permit['keys_prefixes'][tag]['rows']
        assert sha256(raw).hexdigest()==permit['keys_prefixes'][tag]['keys_sha256']
        assert tuple(sorted(frame.ticker.unique()))==NAMES
        dates=[];values=[]
        for name in NAMES:
            part=frame[frame.ticker==name].sort_values('date')
            dates.append(part.date.to_numpy('datetime64[D]'));values.append(part.rv.to_numpy(float))
        libraries={h:[] for h in (1,5,22)}
        blocks=[f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
        for block in blocks:
            period=pd.Period(block,freq='Q' if 'Q' in block else 'Y')
            cut=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
            past=[d[d<cut] for d in dates];qpast=[q[d<cut] for d,q in zip(dates,values)]
            model=process.fit(NAMES,past,qpast,cut)
            civil=np.arange(cut,end+np.timedelta64(1,'D'),dtype='datetime64[D]')
            issued=process.query(model,NAMES,dates,values,civil)
            current=[];source=[]
            for hi,h in enumerate((1,5,22)):
                key=f'{tag}_{block}_{h}';record=manifest['arrays'][key]
                with np.load(OUT/record['file'],allow_pickle=False) as archive:
                    if len(archive.files)!=len(set(archive.files)) or not set(archive.files)<=payload_fields():
                        raise ValueError('FORBIDDEN_RESPONSE_OR_HEAD_PAYLOAD')
                    arrays={k:archive[k].copy() for k in archive.files}
                with np.load(ROOT/'civil_provider_dev/data'/native_rows[key]['file'],allow_pickle=False) as native:
                    assert tuple(native['names'])==NAMES and int(native['h'])==h
                    assert str(native['tag'])==tag and str(native['block'])==block
                    s=native['s'].copy();lj=native['L_J'].copy()
                if current:check.same(s,current[0]['s'])
                assert np.isfinite(lj).all() and (lj>0).all()
                check.same(arrays['s'],s);check.same(arrays['names'],NAMES)
                assert str(arrays['tag'])==tag and str(arrays['block'])==block and int(arrays['h'])==h
                assert str(arrays['source_native_sha'])==native_rows[key]['sha256']==record['source_native_sha']
                check.same(arrays['cut'],cut);check.same(arrays['end'],end)
                params=check.process(arrays,model,NAMES,cut)
                assert sha256(packet(params)).hexdigest()==str(arrays['parameter_sha'])==record['parameter_sha']
                check.same(arrays['civil_s'],civil)
                for name in ('reason','state','last_date'):check.same(arrays['civil_'+name],issued[name])
                check.same(arrays['civil_mu'],issued['mu'][:,:,:,hi],strict=True)
                at=np.searchsorted(civil,s);np.testing.assert_array_equal(civil[at],s)
                mu=issued['mu'][at,:,:,hi];ready=issued['reason'][at]==0
                check.same(arrays['query_mu'],mu,strict=True);check.same(arrays['query_LJ'],lj)
                check.same(arrays['query_ready'],ready)
                check.same(arrays['query_state'],issued['state'][at])
                check.same(arrays['query_last_date'],issued['last_date'][at])
                check.same(arrays['query_x'],check.features(mu,lj,ready))
                check.versions(arrays)
                for name,value in bank.gather(libraries[h],cut).items():check.same(arrays[name],value)
                detail=bank.potential(arrays)
                for name,value in detail.items():check.same(arrays[name],value)
                summaries.append(dict(branch=tag,block=block,h=h,potential=bool(detail['potential']),
                    active=len(detail['active']),rank_H=int(detail['rank'][0]),rank_S=int(detail['rank'][1]),
                    teachers=len(arrays['train_s'])))
                reports.append(dict(file=record['file'],sha256=record['sha256']))
                physical+=int(np.isfinite(arrays['query_mu']).sum());current.append(arrays)
                print('PASS '+key,flush=True)
            # Target-date metadata only after every current horizon quote checked.
            if 'Q' in block:
                targets=[];masks=[]
                for h in (1,5,22):
                    key=f'{tag}_{block}_{h}'
                    with np.load(ROOT/'civil_provider_dev/data'/native_rows[key]['file'],allow_pickle=False) as native:
                        value=native['v'].copy()
                        check.same(value,native_clock.targets(dates,current[0]['s'],h,end))
                        targets.append(value);masks.append(native['mask19'].copy())
                joint=np.stack(targets,axis=2)
                for h,quote in zip((1,5,22),current):
                    bank.append(libraries[h],quote,joint,masks,end,f'{tag}_{block}_{h}')
    assert summaries==manifest['blocks']
    gates=[]
    for tag in ('full','T2019'):
        for h in (1,5,22):
            rows=[r for r in summaries if r['branch']==tag and r['h']==h]
            quarters=[r for r in rows if 'Q' in r['block']];outer=[r for r in rows if 'Q' not in r['block']]
            n=sum(r['potential'] for r in quarters)
            gates.append(dict(branch=tag,h=h,quarters=n,total=len(quarters),outer=outer[0]['potential'],
                passed=4*n>=3*len(quarters) and outer[0]['potential']))
    assert gates==manifest['gates'] and bool(manifest['passed'])==all(r['passed'] for r in gates)
    result=dict(passed=True,files=54,personal=918,process_models=18,physical_quote_values=physical,
        independent_raw_S01=True,source_key_domain=True,presence_state_scale=True,joint_prior_direct_R=True,
        immutable_teacher_versions=True,correct_h_native_anchor=True,raw_personal_target_clock=True,rank_spectra=True,potential_gates=gates,
        global_potential_passed=all(r['passed'] for r in gates),head_fit=0,current_Y_reads=0,quality=0,
        primary_manifest_sha256=args.manifest_sha256,process_auth_sha256=args.grant_sha256,
        source_code_lock_sha256=args.lock_sha256,numeric_review_sha256=args.numeric_review_sha256,artifacts=reports)
    path=DOC/'process_validation.json'
    if args.check:assert json.loads(path.read_text())==result
    else:
        with path.open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2);stream.write('\n')
    print('PASS independent A1 process54; head/currentY/quality0',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--process-root-authorized',action='store_true')
    for key in ('manifest','grant','lock','numeric-review'):parser.add_argument('--'+key+'-sha256',default='')
    parser.add_argument('--check',action='store_true')
    run(parser.parse_args())
