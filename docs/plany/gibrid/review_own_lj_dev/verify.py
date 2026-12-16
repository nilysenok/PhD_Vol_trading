"""Independent development-only source/teacher/issue and legacy parity audit."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[4]
ROOT=REPO/'docs/plany/gibrid'
OUT=Path(__file__).resolve().parent
H=(1,5,22)


def same(a,b):
    assert np.shape(a)==np.shape(b)
    if np.asarray(a).dtype.kind in 'fc':
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-11,equal_nan=True)
        finite=np.isfinite(a)&np.isfinite(b)
        if finite.any():
            denom=np.maximum(abs(np.asarray(a)[finite]),abs(np.asarray(b)[finite]))
            np.testing.assert_array_less(abs(np.asarray(a)[finite]-np.asarray(b)[finite]),1e-11*np.maximum(denom,1e-300)+1e-300)
    else:np.testing.assert_array_equal(a,b)


def source(end):
    # Separate direct parquet path/reader; no final endpoint or component loader.
    assert end in ('2016-12-31','2018-12-31')
    import pyarrow.parquet as pq
    price=REPO.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
    fields=['ticker','date','rv','jump']+(['bv'] if 'bv' in pq.read_schema(price).names else [])
    frame=pd.read_parquet(price,columns=fields,filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(np.asarray(end).item()))])
    frame=frame.sort_values(['ticker','date']).reset_index(drop=True)
    assert frame.ticker.nunique()==17 and frame.date.max()<=pd.Timestamp(end)
    assert not frame.duplicated(['ticker','date']).any()
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').set_index(['end','ticker'])
    for name,g in frame.groupby('ticker'):
        digest=sha256(pd.util.hash_pandas_object(g,index=False).to_numpy().tobytes()).hexdigest()
        assert digest==refs.loc[(end,name),'source_sha']
    return frame


def raw_query(frame,s,names,end,h):
    b=np.empty((len(s),17));y=np.full_like(b,np.nan)
    v=np.full(b.shape,np.datetime64('NaT','D'))
    for j,name in enumerate(names):
        own=frame[(frame.ticker==name)&(frame.date<=pd.Timestamp(np.asarray(end).item()))]
        d=own.date.to_numpy('datetime64[D]');rv=own.rv.to_numpy()
        for k,day in enumerate(s):
            ix=d.searchsorted(day)
            valid=np.isfinite(rv[:ix])&(rv[:ix]>0)
            if name=='IRAO':valid&=d[:ix]!=np.datetime64('2015-01-20')
            assert valid.any()
            b[k,j]=np.cumsum(np.where(valid,rv[:ix],0.))[-1]/valid.sum()
            if ix>=22 and valid[-22:].all():b[k,j]=rv[ix-22:ix].mean()
            if ix<len(d) and d[ix]==day and ix+h<len(d):y[k,j]=rv[ix+h];v[k,j]=d[ix+h]
    return b,y,v


def issue(a,prefix,parent,zkey,maskkey):
    ids=a[prefix+'_active'];beta=a[prefix+'_beta'];shift=np.zeros_like(parent)
    if len(ids):
        z=a[zkey][:,ids]-a[prefix+'_center']
        if prefix=='fit19':
            scale=a[prefix+'_scale']
            z=np.divide(z,scale,out=np.zeros_like(z),where=scale>1e-12).clip(-1,1)
            z=z[:,:,[*range(13),13,17]]
        else:z=z[:,:,:10]
        shift[:,ids]=np.sum(z*beta[None],axis=-1)
        shift[~a[maskkey]]=0
        x=a[prefix+'_design'];r=a[prefix+'_rho']
        w=r*np.exp(-np.sum(x*beta[:,None],axis=-1))
        g=np.sum(x*(1-w)[:,:,None],axis=1)+44*beta-22/len(ids)*beta.sum(axis=0)
        assert np.linalg.norm(g)<=1.1e-11
    return parent*np.exp(shift)


def bank(a,prefix,old,den_names):
    expected=[]
    for previous in old:
        mask=previous['mask16' if prefix=='bank16' else 'mask19']
        d,i=np.where(mask)
        expected.append(dict(s=previous['s'][d],v=previous['v'][mask],i=i,
                             denominator=np.column_stack([previous[n][mask] for n in den_names]),
                             sourceblock=np.full(len(d),previous['block'].item()),Y=previous['Y'][mask],
                             z=previous['z16' if prefix=='bank16' else 'z19'][mask]))
    for field in ('s','v','i','denominator','sourceblock','z'):
        if expected:same(a[prefix+'_'+field],np.concatenate([r[field] for r in expected]))
        else:assert len(a[prefix+'_'+field])==0
    den=a[prefix+'_denominator']
    assert sha256(np.ascontiguousarray(den,dtype='<f8').tobytes()).hexdigest()==a[prefix+'_denominator_sha256'].item()
    if expected:
        y=np.concatenate([r['Y'] for r in expected])
        rho=y[:,None]/den if prefix=='bank16' else y/den[:,0]
        same(a[prefix+'_rho'],rho)
        assert ((a[prefix+'_s']<a[prefix+'_v'])&(a[prefix+'_v']<a['cut'])).all()


def main():
    # Gate executes before direct raw parquet or any oracle values are read.
    from models_v2.gl3v.gibrid.own_lj_gate import preflight,DOC
    from docs.plany.gibrid.review_own_lj_dev import state_reference
    seal=preflight(check=True)
    manifest=json.loads((DOC/'data/manifest.json').read_text())
    assert manifest['keys']==54 and not manifest['metrics_computed'] and not manifest['final_panels_read']
    refs={r['key']:r for r in manifest['records']}
    scalar=0;count=0;bitwise=0;max_abs=0.;max_rel=0.
    for tag,end,year in [('full','2016-12-31',2016),('T2019','2018-12-31',2018)]:
        frame=source(end);names=sorted(frame.ticker.unique())
        blocks=list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
        previous={h:[] for h in H}
        for block in blocks:
            cut=np.datetime64(block.start_time,'D');endblock=np.datetime64(block.end_time,'D')
            stats,pars,rate,states=state_reference.block(frame,names,cut,endblock)
            for h in H:
                key=f'{tag}_{block}_{h}';file=DOC/'data'/refs[key]['file']
                assert sha256(file.read_bytes()).hexdigest()==refs[key]['sha256']
                with np.load(file,allow_pickle=False) as d:a={k:d[k] for k in d.files}
                same(a['names'],np.array(names));assert int(a['h'])==h
                assert a['tag'].item()==tag and a['block'].item()==str(block)
                b,y,v=raw_query(frame,a['s'],names,a['end'],h)
                same(a['B'],b);same(a['Y'],y);same(a['v'],v)
                np.testing.assert_allclose(a['state_stats'],stats,atol=1e-11,rtol=1e-11,equal_nan=True)
                np.testing.assert_allclose(a['state_parameters'],pars,atol=1e-11,rtol=1e-11)
                np.testing.assert_allclose(a['state_rate'],rate,atol=1e-11,rtol=1e-11)
                for j,path in enumerate(states):
                    same(a[f'state_dates_{j}'],path[0])
                    np.testing.assert_allclose(a[f'state_path_{j}'],path[1],atol=1e-11,rtol=1e-11)
                reference_xp=np.column_stack([state_reference.forecast(path,pars[j,1],a['s'],h) for j,path in enumerate(states)])
                same(a['XP'],reference_xp)
                good=(y>0)&~((np.array(names)=='IRAO')[None,:]&(v==np.datetime64('2015-01-20')))
                same(a['mask16'],good&a['ready16']);same(a['mask19'],good&a['ready19'])
                same(a['T0'],issue(a,'fit16',a['XP'],'z16','ready16'))
                same(a['L_J'],issue(a,'fit19',a['T0'],'z19','ready19'))
                bank(a,'bank16',previous[h],('XP','O','T0','R'))
                bank(a,'bank19',previous[h],('T0',))
                with np.load(ROOT/'early_828'/f'evaluate_{tag}_{block}_{h}.npz',allow_pickle=False) as oracle:
                    same(a['s'],oracle['s']);same(a['names'],oracle['names'])
                    for name in ('B','XP','T0','L_J'):
                        same(a[name],oracle[name]);scalar+=a[name].size
                        assert np.isfinite(a[name]).all() and (a[name]>0).all()
                        own_bytes=np.ascontiguousarray(a[name],dtype='<f8').tobytes()
                        legacy_bytes=np.ascontiguousarray(oracle[name],dtype='<f8').tobytes()
                        bitwise+=int(sha256(own_bytes).digest()==sha256(legacy_bytes).digest())
                        difference=abs(a[name]-oracle[name])
                        max_abs=max(max_abs,float(difference.max(initial=0)))
                        max_rel=max(max_rel,float((difference/np.maximum(abs(a[name]),abs(oracle[name]))).max(initial=0)))
                if str(block)!=str(year):previous[h].append(a)
                count+=1;print(key,'PASS',flush=True)
    result=dict(scope='OWN_LJ_DEV_REPLAY_ONLY',keys=count,selected_matrices=count*4,
                forecast_scalars_checked=scalar,legacy_matrices_bitwise_equal=bitwise,
                maximum_legacy_absolute_error=max_abs,maximum_legacy_relative_error=max_rel,source_raw_read='independent filtered parquet',
                independent_checks=['B','independent scalar XP fit/filter/forecast','targets/session dates','training masks','issue from frozen beta','immutable teachers','permanent cross-quarter banks'],
                legacy_oracle_parity=True,metrics_computed=0,final_panels_read=0,passed=True)
    assert count==54
    (OUT/'DEV_EQUALITY.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
