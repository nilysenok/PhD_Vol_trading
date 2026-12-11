"""Standalone independent43 development admission audit. No gate variants."""
import sys,json,hashlib,copy,subprocess
from pathlib import Path
import numpy as np,pandas as pd
import saved43 as A
from own43_core import TICKERS,positions,reconstruct
from own43_metrics import metrics
ROOT=A.ROOT;REVIEW=Path('/tmp/trend43_review');READS=[]


def load_data():
    # Production imports below are DATA ONLY, never signals/strategy/selection/metrics.
    sys.path.insert(0,str(ROOT/'scripts/trend'))
    import cel_dannye as D
    import cel_dannye3 as D3
    import cel_div as DIV
    reader=pd.read_parquet
    allowed={str(Path(p).resolve()) for p in (D.HOURLY,D.IMOEX,D.RATE_MACRO)}
    before=json.loads(Path('/tmp/trend43_precount/result/result.json').read_text())
    expected={x['path']:x['bounded_frame_sha256'] for x in before['reads']}
    def bounded(path,*args,**kw):
        path=Path(path).resolve();assert str(path) in allowed,'Unexpected raw input'
        filters=kw.get('filters');assert filters and len(filters)==1
        col,op,date=filters[0];assert col in ('datetime','date','begin') and op=='<' and pd.Timestamp(date)<=pd.Timestamp('2021-12-31')
        q=reader(path,*args,**kw);assert pd.to_datetime(q[col]).max()<pd.Timestamp('2021-12-31')
        digest=hashlib.sha256(pd.util.hash_pandas_object(q,index=True).values.tobytes()).hexdigest()
        assert digest==expected[str(path)],'Raw frame differs from accepted precount'
        READS.append({'path':str(path),'filters':str(filters),'rows':len(q),'sha256':digest})
        return q
    pd.read_parquet=bounded
    try:
        h=D3.read_hourly('razrabotka');rate=D.read_rate('razrabotka');idx=D.read_imoex('razrabotka')
        mk=D3.build_market3(h,idx,'razrabotka',D.last_day('razrabotka'),rate)
        svod=DIV.read_svod('razrabotka');ev=DIV.events_by_ticker(svod,mk.cal['D']);DIV.check_events(mk,ev)
        cash=DIV.with_dividends(mk,ev,False)
    finally:pd.read_parquet=reader
    assert set(cash.bars['D'])==set(TICKERS)
    assert all(b.day.max()<=np.datetime64('2021-12-30') for per in cash.bars.values() for b in per.values())
    return cash,rate


def compare(result,saved):
    q=saved.copy();diff={k:0. for k in ('P','G','Gn','C','E','M','scale')}
    assert set(q.ticker)==set(TICKERS)
    for j,t in enumerate(TICKERS):
        z=q[q.ticker==t].sort_values('date');ix=np.searchsorted(result['dates'],z.date.to_numpy().astype('datetime64[D]'))
        assert np.array_equal(result['dates'][ix],z.date.to_numpy().astype('datetime64[D]'))
        assert np.array_equal(result['dates'][result['M'][:,j]&(result['dates']>=np.datetime64('2015-01-05'))],z.date.to_numpy().astype('datetime64[D]'))
        for key,col in [('P','pos'),('G','g_close'),('Gn','g_next'),('C','cost'),('E','entries')]:
            diff[key]=max(diff[key],float(np.max(abs(result[key][ix,j]-z[col].values))))
        assert np.all(z.scale.to_numpy()==17/3)
    assert max(diff.values())<1e-11,('independent simulation mismatch',diff)
    return diff


def fingerprint(mk):
    out={}
    for tf,per in mk.bars.items():
        for t,b in per.items():
            for f in ('o','h','l','c','day','days','div'):
                v=getattr(b,f,None)
                if v is not None:out[tf+'/'+t+'/'+f]=hashlib.sha256(np.asarray(v).tobytes()).hexdigest()
    out['rate']=hashlib.sha256(mk.rate.index.values.tobytes()+mk.rate.values.tobytes()).hexdigest()
    return out


def historical_pins(inventory):
    # Parent-authorized EXACT doc-only commit after the successful43 stages.
    changes={'docs/plany/trend/CEL_KARTOCHKA.md','docs/plany/trend/PEREDACHA.md',
             'docs/plany/trend/ZHURNAL.md','docs/plany/trend/GATES44.md',
             'docs/plany/trend/zadaniya/L77_cel_krug44.md'}
    git=lambda *a:subprocess.check_output(['git',*a],cwd=ROOT)
    observed=set(git('diff','--name-only','4bc3ee561','6004b9ae1').decode().splitlines())
    assert observed==changes
    before={};evidence={}
    for path,digest in inventory.items():
        p=Path(path);actual=A.sha(p)
        rel=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else ''
        if rel in changes:
            old=git('show','4bc3ee561:'+rel);now=git('show','6004b9ae1:'+rel)
            assert hashlib.sha256(old).hexdigest()==digest,('historical doc pin differs',path)
            assert p.read_bytes()==now,('unexpected current doc delta',path)
            evidence[rel]={'historical4bc_sha256':digest,'current6004_sha256':actual}
        else:assert actual==digest,('frozen scientific/source input changed',path)
        before[path]=actual
    for rel in changes:
        p=ROOT/rel;now=git('show','6004b9ae1:'+rel);assert p.read_bytes()==now
        before[str(p)]=hashlib.sha256(now).hexdigest()
    return before,evidence


def run(output):
    # All saved registry/metadata inputs are pinned before any model calculation.
    summary=A.audit();selected=summary['selected'];assert set(selected)<=set(A.SPEC)
    inventory=json.loads(Path('/tmp/trend43_run/closed_source_hashes.json').read_text())
    before,doc_history=historical_pins(inventory)
    simulations={}
    if selected:
        assert set(selected)=={'G43B'},'Unexpected qualified family: own implementation required'
        mk,rate=load_data();rawfp=fingerprint(mk)
        for fam,p in selected.items():
            assert p['y']==50 and p['x'] in (10,20)
            pos=positions(mk,p['x'],p['y']/100);result=reconstruct(mk,'H4',pos)
            q=A.read(p['name']);diff=compare(result,q)
            calc={key:metrics(result,rate,key) for key in ('full','h1','h2')};next_metrics=metrics(result,rate,'full','next')
            for key,meta in [('full','sharpe_metadata'),('h1','h1_metadata'),('h2','h2_metadata')]:assert calc[key]['sharpe']==p[meta],(key,calc[key]['sharpe'],p[meta])
            assert next_metrics['sharpe']==p['next_metadata']
            for k,meta in [('orig17',p['shares']['orig17']),('calendar_income_legacy',p['ret_calendar_metadata']),('dd',p['dd_metadata'])]:
                assert abs(calc['full'][k]-meta)<1e-8,(k,calc['full'][k],meta)
            assert min(calc[k]['sharpe'] for k in calc)>=.92 and calc['full']['orig17']>=summary['control_orig17'] and calc['full']['calendar_income_legacy']>=14.8
            corrupt={}
            for cutoff in (np.datetime64('2018-06-01'),np.datetime64('2020-06-01')):
                bad=copy.deepcopy(mk)
                for per in bad.bars.values():
                    for bars in per.values():
                        future=bars.day>cutoff
                        for k in ('o','h','l','c'):getattr(bars,k)[future]*=1.5
                        if bars.div is not None:bars.div[future]*=2
                bad.rate.loc[bad.rate.index>pd.Timestamp(cutoff)]=.9
                dd,cc=bad.ref['idx'];cc[dd>cutoff]*=1.5
                gotpos=positions(bad,p['x'],.5);got=reconstruct(bad,'H4',gotpos)
                keep=result['dates']<=cutoff;delta={}
                for field in ('P','G','Gn','C','E','M'):
                    if field=='M':assert np.array_equal(result[field][keep],got[field][keep]);delta[field]=0.
                    else:delta[field]=float(np.max(abs(result[field][keep]-got[field][keep])))
                prefix=(result['grid']//64).astype('datetime64[D]')<=cutoff
                delta['weights']=float(np.max(abs(result['weights'][prefix]-got['weights'][prefix])))
                assert max(delta.values())<1e-12,(cutoff,delta)
                corrupt[str(cutoff)]=delta
            assert fingerprint(mk)==rawfp
            simulations[p['name']]={'max_diff':diff,'metrics':calc,'next_metrics':next_metrics,'leverage_max':result['leverage_max'],'future_tamper':corrupt,'own_previous_day_whole_phase':True}
    for p,digest in before.items():assert A.sha(p)==digest,('input changed after audit',p)
    verdict='ADMIT DEVELOPMENT ONLY: independently reconstructed nonduplicate dv candidate' if selected else 'NO CANDIDATE after own eligibility and full historical U6'
    out={'verdict':verdict,'gate_authorized':False,'root_changed':False,'fullsim_executed':bool(simulations),'selection':summary,'simulations':simulations,'raw_train_reads':READS,
            'source_count_verified':len(before),'authorized_historical_doc_delta':doc_history,
            'run1_stop':'Saved24/U6 executed, then historical card pin mismatch after parent doc-only6004; no raw market/model loaded; retry explicitly authorized',
            'limits':'Own full model only for final qualified dv candidate; all24 orig17/K independently, other models Sharpe/return/DD are saved metadata. Actual2022/gates/heldout never loaded; stage code/science unchanged.'}
    Path(output).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'verdict':verdict,'selected':list(simulations),'source_count':len(before),'max_diff':{n:x['max_diff'] for n,x in simulations.items()}},indent=2),flush=True)


if __name__=='__main__':run(sys.argv[1])
