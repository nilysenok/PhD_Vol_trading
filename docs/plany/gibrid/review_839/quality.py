"""Independent fixed-forecast quality. Run only after root/scorer freeze and release."""
from pathlib import Path
from hashlib import sha256
import sys,json,subprocess
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"review_837"))
from source_inputs import BASE
from native_inputs import calendar
OUT=Path(__file__).resolve().parent
FINAL=('C','I','S','K')
REFS=('XP','T0','C_J','L_J','D','R','F835','V837','N838','A838','K838','C','I','K')

def t_state(frame,names,origins):
    out=np.full((len(origins),17),-1,int)
    for j,name in enumerate(names):
        a=frame.loc[frame.ticker==name].sort_values('date');d=a.date.to_numpy(dtype='datetime64[D]');rv=a.rv.to_numpy()
        for k,pos in enumerate(np.searchsorted(d,origins)):
            if pos<22:continue
            v=rv[pos-22:pos];days=d[pos-22:pos]
            if not (np.isfinite(v).all() and (v>0).all()):continue
            if name=='IRAO' and np.any(days==np.datetime64('2015-01-20')):continue
            integer=[int(value) for value in np.rint(v*1.e12)]
            out[k,j]=int(17*sum(integer[17:])>5*sum(integer[:17]))
    return out

def main():
    sys.path.insert(0,str(BASE.parents[2]))
    from models_v2.gl3v.gibrid.input839 import guard
    guard(caller=BASE.parents[2]/'models_v2/gl3v/gibrid/evaluate839.py')
    validation=json.loads((OUT/'fit_validation.json').read_text())
    assert validation['passed'] and validation['files']==54 and validation['personal']==918
    assert validation['solvers']==96 and validation['forecast_values']==308040
    assert all(validation[k] for k in ('raw_S01_selected_targets','canonical_h_anchor','decoded_decimal_certified','C_immutable_bitwise'))
    assert validation['currentY'] is False and validation['quality'] is False
    assert all(row['passed'] for row in validation['gates'])
    repo=BASE.parents[2]
    for path in [OUT/'fit_validation.json',repo/'models_v2/gl3v/gibrid/evaluate839.py']:
        frozen=subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(repo))],cwd=repo)
        assert path.read_bytes()==frozen,'quality/scorer must be frozen'
    for item in validation['artifacts']:
        assert sha256((BASE/'early_839'/item['file']).read_bytes()).hexdigest()==item['sha256']
        canonical=BASE/'early_828'/('evaluate_'+item['file'])
        assert canonical.read_bytes()==subprocess.check_output(['git','show','HEAD:'+str(canonical.relative_to(repo))],cwd=repo)
    sys.path.insert(0,str(repo))
    from models_v2.gl3v.gibrid.screen591 import source
    frames={tag:source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]}
    ledger=pd.read_csv(BASE/'deep_839/ledger.csv',dtype={'block':str});personal={};days=[];groups=[];checked=0;values=0
    assert len(ledger)==864 and not ledger.duplicated(['branch','block','h','rule']).any()
    for item in validation['artifacts']:
        path=BASE/'early_839'/item['file'];tag,block,htext=path.stem.split('_');h=int(htext)
        with np.load(path) as a,np.load(BASE/f'early_828/evaluate_{tag}_{block}_{h}.npz') as old,np.load(BASE/f'early_835/{path.name}') as previous:
            np.testing.assert_array_equal(a['query_s'],old['s']);np.testing.assert_array_equal(a['query_LJ'],old['L_J'])
            end=pd.Period(block,freq='Q' if 'Q' in block else 'Y').end_time
            frame=frames[tag].loc[frames[tag].date<=end]
            _,_,_,yy=calendar(frame,old['names'],old['s']);y=yy[:,:,(1,5,22).index(h)]
            np.testing.assert_allclose(y,old['y'],atol=0,rtol=0,equal_nan=True)
            forecasts={rule:old[rule] for rule in ('B','XP','T0','C_J','L_J','D','R')};forecasts['F835']=previous['forecasts'][1]
            with np.load(BASE/f'early_837/{path.name}') as kernel:forecasts['V837']=kernel['forecasts'][2]
            with np.load(BASE/f'early_838/{path.name}') as shared:
                forecasts.update({k:shared['forecasts'][i] for k,i in [('N838',0),('A838',1),('K838',3)]})
                assert a['forecasts'][0].tobytes()==shared['forecasts'][2].tobytes()
            forecasts.update(dict(zip(FINAL,a['forecasts'])))
            mask=y>0;counts=mask.sum(0);q={};table=ledger[(ledger.branch==tag)&(ledger.block==block)&(ledger.h==h)].set_index('rule')
            assert set(table.index)==set(forecasts)
            t=t_state(frame,old['names'],old['s']) if 'Q' not in block else None
            for rule,f in forecasts.items():
                assert np.isfinite(f).all() and (f>0).all()
                assert sha256(np.ascontiguousarray(f,dtype='<f8').tobytes()).hexdigest()==table.loc[rule,'sha256']
                ratio=np.ones_like(y);ratio[mask]=y[mask]/f[mask];loss=ratio-np.log(ratio)-1;q[rule]=loss
                individual=[];rmse=[];mae=[]
                for j,name in enumerate(old['names']):
                    error=y[mask[:,j],j]-f[mask[:,j],j]
                    individual.append(float(loss[mask[:,j],j].mean()));rmse.append(float(np.sqrt(np.mean(error**2))));mae.append(float(np.mean(abs(error))))
                    if 'Q' not in block:personal[tag,h,str(name),rule]=individual[-1]/17
                for field,value in zip(('loss','rmse','mae'),(np.mean(individual),np.mean(rmse),np.mean(mae))):
                    np.testing.assert_allclose(value,table.loc[rule,field],atol=1.e-11,rtol=1.e-11)
                assert (table.loc[rule,'n'],table.loc[rule,'zeros'],table.loc[rule,'days'])==(mask.sum(),(y==0).sum(),len(y))
                checked+=1;values+=f.size
                if 'Q' not in block:
                    delta=(loss-q['B'])/(17*counts)
                    for label,keys in [('ticker',old['names']),('month',old['s'].astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
                        for key in np.unique(keys):
                            take=mask&(keys==key)
                            if take.any():groups.append(dict(branch=tag,block=block,h=h,rule=rule,axis=label,key=str(key),n=int(take.sum()),dq=float(delta[take].sum())))
            if 'Q' not in block:
                for ref in REFS:
                    gain=np.sum((q[ref]-q['S'])/(17*counts),axis=1)
                    np.testing.assert_allclose(gain.sum(),table.loc[ref,'loss']-table.loc['S','loss'],atol=1.e-12)
                    days.extend(dict(branch=tag,block=block,h=h,control=ref,date=str(d),gain=float(v)) for d,v in zip(old['s'],gain))
    for name,rows,keys in [('days',days,['branch','block','h','control','date']),('groups',groups,['branch','block','h','rule','axis','key'])]:
        own=pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
        ref=pd.read_csv(BASE/f'deep_839/{name}.csv',dtype={'block':str,'key':str}).sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(own[ref.columns],ref,atol=1.e-11,rtol=1.e-11,check_dtype=False)
    decisions=pd.read_csv(BASE/'deep_839/decision.csv');support=pd.read_csv(BASE/'early_839/support.csv',dtype={'block':str})
    assert len(decisions)==6 and not decisions.duplicated(['branch','h','rule']).any()
    for row in decisions.itertuples():
        sub=ledger[(ledger.branch==row.branch)&(ledger.h==row.h)];meta=support[(support.branch==row.branch)&(support.h==row.h)];wins=0;outer=0
        for st in meta.itertuples():
            a=sub[sub.block==st.block].set_index('rule')
            good=bool(st.active) and all(a.loc['S','loss']+1e-12<a.loc[k,'loss'] for k in REFS)
            good&=all(a.loc['S',field]<=a.loc[k,field] for field in ('rmse','mae') for k in ('XP','L_J'))
            if 'Q' in st.block:wins+=int(good)
            else:outer=int(good)
        names=sorted({key[2] for key in personal if key[:2]==(row.branch,row.h)})
        n=sum(all(personal[row.branch,row.h,name,'S']+1e-12<personal[row.branch,row.h,name,k] for k in REFS) for name in names)
        quarters=int(meta.block.str.contains('Q').sum());passed=int(wins*4>=quarters*3 and outer and n>=9)
        assert (wins,outer,n,passed)==(row.quarters,row.outer,row.names,row.passed)
    result=dict(ledger=checked,forecast_values_sha_verified=values,daily=len(days),groups=len(groups),decisions=6,passed=True,raw_S01_current_labels=True)
    (OUT/'quality_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

if __name__=='__main__':
    if '--verify-quality-root-authorized' not in sys.argv:raise SystemExit('STOP: quality requires root/scorer freeze and completed primary release')
    main()
