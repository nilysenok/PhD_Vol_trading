"""Independent replay helpers exercised on invented primary pipeline only."""
from types import SimpleNamespace
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from . import process_guard as guard,process_reference as process,process_compare as check,bank_reference as bank,native_clock
from models_v2.gl3v.gibrid import a1_quotes840 as pipeline,a1_native840 as native

DOC=Path(__file__).resolve().parent


def main():
    try:guard.authorize(SimpleNamespace(process_root_authorized=False),'unused')
    except ValueError as exc:assert str(exc)=='INDEPENDENT_A1_PROCESS_READ_NOT_GRANTED'
    else:raise AssertionError('default entry not closed')
    assert len(guard.keys())==54
    for forbidden in ('Y','rho','beta','process_Y','train_r'):
        assert forbidden not in guard.payload_fields()
    ds=np.arange(np.datetime64('2014-01-01'),np.datetime64('2017-01-01'),3)
    frames=[pd.DataFrame(dict(ticker=name,date=pd.to_datetime(ds),
        rv=(1.+.2*np.sin(np.arange(len(ds))/3.))*(1+i/10.))) for i,name in enumerate(native.NAMES)]
    frame=pd.concat(frames,ignore_index=True);received=[]
    def fake(records,tag,block,warm):
        period=pd.Period(block,freq='Q' if 'Q' in block else 'Y')
        start,end=np.datetime64(period.start_time,'D'),np.datetime64(period.end_time,'D')
        origins=ds[(ds>=start)&(ds<=end)][:3]
        if warm:assert sum(block in key for key,_ in received)==3
        result=[]
        for h in (1,5,22):
            target=ds[np.searchsorted(ds,origins)+h]
            row=dict(key=f'{tag}_{block}_{h}',s=origins.copy(),LJ=np.ones((len(origins),17)),source_sha='1'*64)
            if warm:row.update(v=np.broadcast_to(target[:,None],(len(origins),17)).copy(),
                mask=np.broadcast_to((target<=end)[:,None],(len(origins),17)).copy())
            result.append(row)
        return result
    previous=pipeline.native_block;pipeline.native_block=fake
    try:
        generator=pipeline.replay(frame,'full',2016,{})
        for _ in range(6):received.append(next(generator))
        generator.close()
    finally:pipeline.native_block=previous
    dates=[ds.copy() for _ in native.NAMES]
    values=[row.rv.to_numpy(float) for _,row in frame.groupby('ticker',sort=True)]
    libraries={h:[] for h in (1,5,22)}
    for block,offset in (('2015Q1',0),('2015Q2',3)):
        cut=received[offset][1]['cut'];end=received[offset][1]['end']
        model=process.fit(native.NAMES,[d[d<cut] for d in dates],[q[d<cut] for d,q in zip(dates,values)],cut)
        civil=received[offset][1]['civil_s'];issued=process.query(model,native.NAMES,dates,values,civil)
        for hi,h in enumerate((1,5,22)):
            key,a=received[offset+hi]
            assert set(a)<=guard.payload_fields()
            check.process(a,model,native.NAMES,cut)
            check.same(a['civil_mu'],issued['mu'][:,:,:,hi],strict=True)
            at=np.searchsorted(civil,a['s']);ready=issued['reason'][at]==0
            check.same(a['query_x'],check.features(issued['mu'][at,:,:,hi],a['query_LJ'],ready))
            check.versions(a)
            for k,v in bank.gather(libraries[h],cut).items():check.same(a[k],v)
            for k,v in bank.potential(a).items():check.same(a[k],v)
        rows=fake({},'full',block,True);target=np.stack([r['v'] for r in rows],axis=2)
        for h,row in zip((1,5,22),rows):check.same(row['v'],native_clock.targets(dates,row['s'],h,end))
        for hi,h in enumerate((1,5,22)):
            key,a=received[offset+hi]
            bank.append(libraries[h],a,target,[r['mask'] for r in rows],end,key)
    result=dict(passed=True,scope='INDEPENDENT_PROCESS_FRAMEWORK_PURE',historical_reads=0,
        quotes_checked=6,quarters=2,source_reads=0,head_fit=0,quality=0,default_STOP=True,
        response_field_allowlist=True,own_kernel_bridge_features=True,own_teacherbank_potential=True,
        quote_version_hash=True,issue_before_target_metadata=True)
    path=DOC/'process_preparation.json'
    if '--check' in sys.argv:assert json.loads(path.read_text())==result
    else:
        with path.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS independent process framework synthetic6/2; source/head/currentY/quality0')


if __name__=='__main__':main()
