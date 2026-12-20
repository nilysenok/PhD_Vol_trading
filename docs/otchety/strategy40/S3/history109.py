"""Cross-section of the 120 frozen candidates from the first S3 plan."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import pandas as pd
import numpy as np
from thresholds import stamp


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root):
    output = []
    records = list(csv.DictReader((root/'RESULTS.csv').open()))
    assert len(records)==40
    run = root.parents[3]/'data/run/strategy40'
    for n,row in enumerate(records,70):
        assert int(row['round'])==n-69 and sha(root/'PLAN.csv')==row['plan_sha256']
        for field in ('report','verification'):
            assert sha(root/row[field])==row[field+'_sha256']
        log = root/('attempt02.jsonl' if n==70 else f'log{n}.jsonl')
        events = [json.loads(r) for r in log.read_text().splitlines()]
        folder = run/'evidence70'/'02' if n==70 else run/'S3'/str(n)/events[0]['attempt']
        result = root/f'out{n}.json'
        assert sha(folder/'journal.jsonl')==sha(log) and events[-1]['event']=='COMPLETE'
        assert sha(result)==events[-1]['result']==sha(folder/'result.json')
        saved = json.loads(result.read_text())
        assert saved['s4_unchanged'] and saved['control_error']<=1e-12
        if n>70:
            for name,pin in events[0]['files'].items():
                if name=='RESULTS.csv':
                    data = b''.join((root/name).read_bytes().splitlines(keepends=True)[:n-69])
                    actual = hashlib.sha256(data).hexdigest()
                else:
                    actual = sha(root/name)
                assert actual==pin,(n,name)
        for k,r in saved['candidates'].items():
            file = folder/(k+'.npz')
            assert sha(file)==next(x['output'] for x in events if x.get('name')==k)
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
            output.append(dict(candidate=f'{n}{k}',block=1+(n-70)//4,targets=stamp(r),
               sufficient=not r['insufficient'],near=len(r['u6']['blocked']),
               **r['metrics']['main']['full'],net=net,fee=fee,losses=losses,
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
               n=r['dsr']['N'],observed=r['n_sharpes']))
    return pd.DataFrame(output).set_index('candidate')


def summary(df):
    for name,x in dict(levels=df.targets,powered=df.sufficient,near=df.near>0,
          positive=df.delta>0,early=df.early>0,late=df.late>0,
          both=(df.early>0)&(df.late>0),k1=(df.k1_early>0)&(df.k1_late>0),
          equal=(df.equal_early>=0)&(df.equal_late>=0),
          omissions=(df.omit_year>0)&(df.omit_stock>0),
          extra=df.extra>0,trim=df.trimmed>64.65810624874189,
          stressed=df.stressed>0).items():
        print(name,x.sum(),', '.join(df.index[x]) if x.sum()<=20 else '')
    for name in ('delta','early','late','q5','dsr','negative','idle','fee','extra','same','joint','expo'):
        q = df[name]
        print(name,q.idxmin(),round(q.min(),4),round(q.median(),4),q.idxmax(),round(q.max(),4))
    print(df[df.delta>0][['delta','early','late','near','sufficient','omit_year','omit_stock','double','q5']]
          .round(2).to_string())


if __name__=='__main__':
    data = collect(Path(__file__).resolve().parent)
    target = Path(__file__).with_name('CANDIDATES.csv')
    output = data.to_csv(float_format='%.12g',lineterminator='\n')
    if '--write' in sys.argv and not target.exists():
        target.write_text(output)
    if target.exists():
        assert target.read_text()==output
    summary(data)
