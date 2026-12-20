"""Recorded 70–149 and nine append-only clock corrections. No new market runs."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import s3proof
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import history109
from history109 import sha,stamp
fix = dict(zip([f'X{i}{k}' for i in [1,2,3] for k in 'ABC'],
               ['137B','142B','142C','144A','144B','144C','145B','146C','149B']))


def hashes(file):
    with np.load(file) as z:
        a = hashlib.sha256()
        for f in ('main_P','main_G','main_C'):
            v = np.round(z[f][-1765:],12)
            v[v==0.] = 0.
            a.update(v.astype('<f8').tobytes())
        return a.hexdigest()


def collect():
    s3proof.verify()
    first = history109.collect(here.parent)
    assert first.to_csv(float_format='%.12g',lineterminator='\n')==(here.parent/'CANDIDATES.csv').read_text()
    rows = list(csv.DictReader((here/'RESULTS.csv').open()))
    assert len(rows)==40
    base = here.parents[4]/'data/run/strategy40/S3'
    output = []
    for n in range(110,153):
        corrected = n>149
        ix = n-149 if corrected else n
        prefix = 'X'+str(ix) if corrected else str(n)
        src = here/'corrections' if corrected else here
        if not corrected:
            row = rows[n-110]
            assert int(row['round'])==n-109 and row['plan_sha256']==sha(src/'PLAN.csv')
            for label in ('report','verification'):
                assert row[label+'_sha256']==sha(src/row[label])
        log = src/f'log{ix}.jsonl'
        events = [json.loads(v) for v in log.read_text().splitlines()]
        folder = (base/'corrections' if corrected else base)/str(ix)/events[0]['attempt']
        assert events[0]['number']==ix and events[-1]['event']=='COMPLETE'
        assert sha(folder/'journal.jsonl')==sha(log)
        assert sha(folder/'result.json')==sha(src/f'out{ix}.json')==events[-1]['result']
        if corrected:
            for path,pin in events[0]['files'].items():
                assert sha(src/path)==pin
            assert '## Влияние поправки' in (src/f'REPORT{ix}.md').read_text()
            assert events[-1]['result'] in (src/f'VERIFY{ix}.md').read_text()
        saved = json.loads((src/f'out{ix}.json').read_text())
        assert saved['s4_unchanged'] and saved['control_error']<=1e-12

        for k,r in saved['candidates'].items():
            file = folder/(k+'.npz')
            assert sha(file)==next(x['output'] for x in events if x.get('name')==k)
            clock = hashes(file)
            c,x = (r['controls'][key] for key in ('K0','K1'))
            d = c['trading_delta_pp']
            trade = saved['ledger'][k]['main']
            net = trade['total_pp']
            with np.load(file) as z:
                idle = int(np.sum(z['main_P'][-1765:].sum(1)==0))
                fee = z['main_C'][-1765:].sum()*100/17
                flow = (z['main_G'][-1765:]-z['main_C'][-1765:]).mean(1)
                losses = flow[flow<0].sum()*100
                assert abs(net-flow.sum()*100)<1e-8
            assert not r['passes_numeric'] and r['bootstrap']['q5']<=0
            assert r['n_sharpes']==900+3*(n-69)
            assert r['dsr']['N']==2964+3*(n-69)
            assert r['u6']['count']==157+3*(n-70)
            output.append(dict(candidate=prefix+k,block=1+(n-110)//4,targets=stamp(r),
               sufficient=not r['insufficient'],near=len(r['u6']['blocked']),
               action=clock,fail='|'.join(r['fail']),origin=fix.get(prefix+k,prefix+k),
               used=prefix+k not in fix.values(),**r['metrics']['main']['full'],net=net,fee=fee,losses=losses,
               cash=r['cash_pp'],idle=idle,joint=r['joint_loss'],closed=trade['closed'],
               trimmed=trade['without_top_5_pp'],delta=d['main']['full'],
               early=d['main']['h1'],late=d['main']['h2'],
               k1_early=x['trading_delta_pp']['main']['h1'],k1_late=x['trading_delta_pp']['main']['h2'],
               extra=x['decomposition']['full']['added_less_removed_pp'],
               same=x['decomposition']['full']['common']['delta_net_pp'],
               equal_early=c['equal_exposure']['h1']['delta_pp'],equal_late=c['equal_exposure']['h2']['delta_pp'],
               omit_year=min(c['omit_year_pp'].values()),omit_stock=min(c['omit_ticker_pp'].values()),
               double=d['main_double_fee']['full'],delayed=d['both']['full'],
               stressed=d['both_double_fee']['full'],q5=r['bootstrap']['q5'],q167=r['bootstrap']['q167'],
               negative=r['bootstrap']['nonpositive'],dsr=r['dsr']['dsr'],
               q3=r['bootstrap']['q3'],n=r['dsr']['N'],observed=r['n_sharpes']))

    return pd.DataFrame(output).set_index('candidate')


def describe(df):
    print('n',len(df),'levels',[(df[k]*v>=b).sum().item() for k,v,b in
        [('sharpe',1,.620),('ret',1,16.40),('dd',1,-34.9),('wr',1,51.60)]],df.targets.sum())
    for name,x in dict(power=df.sufficient,near=df.near>0,positive=df.delta>0,
         both=(df.early>0)&(df.late>0),k1=(df.k1_early>0)&(df.k1_late>0),
         equal=(df.equal_early>=0)&(df.equal_late>=0),omit=(df.omit_year>0)&(df.omit_stock>0),
         trim=df.trimmed>64.65810624874189,stress=df.stressed>0,
         three=df.targets&df.fail.str.contains('K0_bootstrap')&
               df.fail.str.contains('K0_omit_ticker')&df.fail.str.contains('K0_omit_year')).items():
        print(name,x.sum(),','.join(df.index[x]) if x.sum()<=16 else '')
    for name in ('delta','q5','dsr','negative','idle','fee','joint','expo','sharpe'):
        q = df[name]
        print(name,q.idxmin(),round(q.min(),4),round(q.median(),4),q.idxmax(),round(q.max(),4))


if __name__=='__main__':
    df = collect()
    path = here/'CANDIDATES.csv'
    text = df.to_csv(float_format='%.12g',lineterminator='\n')
    if '--write' in sys.argv and not path.exists():
        s3proof.create(path.name,text.encode())
    if path.exists():
        assert path.read_text()==text
    for part in (df.iloc[:120],df.iloc[:120].query('used'),df.query('used')):
        describe(part)
    d = df.query('used')
    for k,g in d.groupby('action'):
        if len(g)>1:
            print('same',*g.index)
    print(d[(d.early>0)&(d.late>0)][['early','late','k1_early','k1_late','equal_early','equal_late',
        'delta','omit_year','omit_stock','stressed','near','sufficient','negative','q5']].round(2).to_string())
