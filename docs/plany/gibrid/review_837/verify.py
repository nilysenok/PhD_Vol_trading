"""Guarded independent full input/weights/support replay; only after root authorization."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
import pandas as pd
from source_inputs import Source,gate,BASE
from kernel import issue
from native_inputs import anchors,audit
OUT=Path(__file__).resolve().parent

def compare(value,reference,tol=1.e-11):
    if np.asarray(value).dtype.kind in 'fc':np.testing.assert_allclose(value,reference,atol=tol,rtol=tol,equal_nan=True)
    else:np.testing.assert_array_equal(value,reference)

def summary(q,c):
    out={}
    for label,values in [('q',q),('c',c)]:
        for j in range(values.shape[1]):
            out[f'{label}{j}_min']=float(min(values[:,j])) if len(values) else np.nan
            out[f'{label}{j}_max']=float(max(values[:,j])) if len(values) else np.nan
    if len(q):
        z=np.column_stack([np.ones(len(c)),c]);coef=np.linalg.lstsq(z,q,rcond=1.e-12)[0]
        res=q-np.einsum('ij,jk->ik',z,coef)
        out.update(rank_c=int(np.linalg.matrix_rank(z,tol=1.e-12)),rank_cq=int(np.linalg.matrix_rank(np.column_stack([z,q]),tol=1.e-12)),q_residual_max=float(abs(res).max()))
    else:out.update(rank_c=0,rank_cq=0,q_residual_max=np.nan)
    return out

def main():
    admission=gate() # MUST precede source/parser/panel reader and NPZ access.
    source=Source();q0,qfields=source.q0()
    expected=[]
    for tag,year in [('full',2016),('T2019',2018)]:
        blocks=[f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
        expected.extend(f'{tag}_{b}_{h}.npz' for b in blocks for h in (1,5,22))
    folder=BASE/'early_837';assert {p.name for p in folder.glob('*.npz')}==set(expected+['q0_source.npz'])
    manifest=json.loads((folder/'manifest.json').read_text());native_manifest=json.loads((BASE/'early_835/manifest.json').read_text())
    with np.load(folder/'q0_source.npz') as a:
        compare(q0,a['q0'])
        for key,value in qfields.items():compare(value,a[key])
    # The model/source reader is imported only after exact independent source admission.
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
    from models_v2.gl3v.gibrid.screen591 import source as raw_source
    frames={tag:raw_source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]}
    anchor={(tag,h):anchors(tag,h) for tag in frames for h in (1,5,22)}
    personal=[];files=[];total=0;worst=0.
    for filename in sorted(expected):
        path=folder/filename;tag,block,htext=path.stem.split('_');h=int(htext)
        with np.load(path) as a,np.load(BASE/'early_835'/filename) as old:
            for key,description in native_manifest[path.stem].items():
                if key not in a.files:continue
                value=old[key];assert list(value.shape)==description['shape'] and str(value.dtype)==description['dtype']
                assert sha256(value.tobytes()).hexdigest()==description['sha256']
                if key not in ('forecasts','stats','mu','mass','capped','weights_known'):compare(a[key],value)
            assert str(a['native_source_sha256'])==sha256((BASE/'early_835'/filename).read_bytes()).hexdigest()
            ratio=audit(a,BASE/'early_835'/filename,frames[tag],anchor[tag,h])
            train=source.fields(a['train_s']);query=source.fields(a['query_s'])
            for prefix,data in [('train',train),('query',query)]:
                for key,value in data.items():compare(value,a[prefix+'_'+key])
            common=a['train_pathvalid']&train['source_known'];current=a['query_valid']&query['source_known'][:,None]
            compare(common,a['train_common']);compare(current,a['query_common']);compare(q0,a['q0'])
            forecasts=np.broadcast_to(a['query_LJ'],(5,*a['query_LJ'].shape)).copy()
            stats=np.full((*a['query_LJ'].shape,12),np.nan);mass=np.full(forecasts.shape,np.nan);mu=mass.copy()
            cap=np.zeros(forecasts.shape,bool);known=np.zeros(a['query_LJ'].shape,bool)
            for j,name in enumerate(a['names']):
                orig=a['train_i']==j;take=orig&common;s=a['train_s'][orig];v=a['train_v'][orig,(1,5,22).index(h)]
                assert len(np.unique(s))==len(s) and len(np.unique(v))==len(v)
                result=issue(a['train_z'][take],train['c'][take],train['q'][take],a['query_z'][:,j],query['c'],query['q'],q0,
                  ratio[take],a['train_v'][take,(1,5,22).index(h)],train['source_vintage'][take],a['query_LJ'][:,j],current[:,j])
                forecasts[:,:,j],stats[:,j],mass[:,:,j],mu[:,:,j],cap[:,:,j],known[:,j]=result
                changed=[int((abs(np.log(forecasts[2,:,j]/forecasts[k,:,j]))>1.e-12).sum()) for k in (1,3,4)]
                ready=int((stats[:,j,10]==1).sum())
                personal.append(dict(branch=tag,block=block,h=h,ticker=str(name),original_rows=int(orig.sum()),rows=int(take.sum()),
                  vintages=len(np.unique(train['source_vintage'][take])),q_states=len(np.unique(train['q'][take],axis=0)),supported=ready,
                  different_VA=changed[0],different_VM=changed[1],different_VK=changed[2],active=int(ready>=22 and min(changed)>=22),
                  **summary(train['q'][take],train['c'][take])))
            error=abs(forecasts-a['forecasts']);relative=error/a['forecasts']
            assert error.max()<=1.e-11 and relative.max()<=1.e-11,(filename,error.max(),relative.max())
            compare(stats[:,:,7:],a['stats'][:,:,7:],tol=0);compare(stats[:,:,:5],a['stats'][:,:,:5],tol=1.e-8)
            compare(stats[:,:,5:7],a['stats'][:,:,5:7],tol=1.e-8)
            compare(mass,a['mass']);compare(mu,a['mu']);compare(cap,a['capped']);compare(known,a['weights_known'])
            for key in a.files:
                value=a[key];desc=manifest['files'][path.stem][key]
                assert list(value.shape)==desc['shape'] and str(value.dtype)==desc['dtype'] and sha256(value.tobytes()).hexdigest()==desc['sha256']
            total+=forecasts.size;worst=max(worst,float(relative.max()));files.append(dict(file=filename,sha256=sha256(path.read_bytes()).hexdigest()))
        print('PASS',filename,flush=True)
    table=pd.DataFrame(personal).sort_values(['branch','block','h','ticker']).reset_index(drop=True)
    reference=pd.read_csv(folder/'personal.csv').sort_values(['branch','block','h','ticker']).reset_index(drop=True)
    pd.testing.assert_frame_equal(table[reference.columns],reference,check_dtype=False,atol=1.e-11,rtol=1.e-11)
    support=table.groupby(['branch','block','h']).active.sum().reset_index(name='active_names');support['active']=(support.active_names>=9).astype(int)
    ref=pd.read_csv(folder/'support.csv').sort_values(['branch','block','h']).reset_index(drop=True);support=support.sort_values(['branch','block','h']).reset_index(drop=True)
    pd.testing.assert_frame_equal(support[ref.columns],ref,check_dtype=False)
    gates=[]
    for (tag,h),group in support.groupby(['branch','h']):
        quarterly=group.block.str.contains('Q');wins=int(group.loc[quarterly,'active'].sum());outer=int(group.loc[~quarterly,'active'].item());n=int(quarterly.sum())
        gates.append(dict(branch=tag,h=int(h),quarters=wins,total_quarters=n,outer=outer,passed=int(wins*4>=n*3 and outer)))
    g=pd.DataFrame(gates);ref=pd.read_csv(folder/'gate.csv');pd.testing.assert_frame_equal(g[ref.columns],ref,check_dtype=False)
    table.to_csv(OUT/'personal.csv',index=False);g.to_csv(OUT/'gate.csv',index=False)
    report=dict(passed=True,files=54,personal=len(table),forecast_values=total,max_relative_error=worst,gates=gates,
       source_horizon_passed=True,raw_S01_target_passed=True,independent_weights='brentq',artifacts=files)
    (OUT/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print('PASS independent real837',total,'forecasts')

if __name__=='__main__':
    if '--verify-root-authorized' not in sys.argv:raise SystemExit('STOP: only explicit root-authorized verification; no automatic reads')
    main()
