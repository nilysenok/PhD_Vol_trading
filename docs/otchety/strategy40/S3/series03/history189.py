"""Read all 380 original and corrective books in order without rerunning the market."""
import sys
import csv
import json
import numpy as np
import pandas as pd
import after172
from flow3 import S3,S2,X,HERE,digest,pin3,s
from after172 import Y
from thresholds import stamp
import history149
import ybase

origins = dict(history149.fix)
origins.update({f'Y{n}{k}':label for n in range(1,5)
                for k,label in zip(ybase.CANDIDATES[n],ybase.ACTIVE[n].split())})
assert len(set(origins.values()))==len(origins)==20
parts = ('h1','h2')
shifts = ('entry','exit','both','main_double_fee','both_double_fee')


def sources():
    for n in range(70,190):
        if n==150:
            for j in range(1,4):
                yield X,j,'X'+str(j),s.ROOT/'corrections'
        if n==173:
            for j in range(1,5):
                yield Y,j,'Y'+str(j),s.ROOT/'payments'
        yield (S3 if n<=109 else S2 if n<=149 else HERE),n,str(n),s.ROOT


def records():
    assert pin3.check()==40
    old = history149.collect()
    assert old.to_csv(float_format='%.12g',lineterminator='\n')==(S2/'CANDIDATES.csv').read_text()
    for folder in (S3,S2,HERE):
        rows = list(csv.DictReader((folder/'RESULTS.csv').open()))
        assert len(rows)==40
        for seq,r in enumerate(rows,1):
            assert int(r['round'])==seq and digest(folder/'PLAN.csv')==r['plan_sha256']
            for field in ('report','verification'):
                assert digest(folder/r[field])==r[field+'_sha256']
    count = 0
    for folder,n,index,base in sources():
        path = folder/('attempt02.jsonl' if n==70 else f'log{n}.jsonl')
        events = list(map(json.loads,path.read_text().splitlines()))
        first,last = events[0],events[-1]
        assert first['event']=='START' and last['event']=='COMPLETE'
        source = base.parent/'evidence70'/'02' if n==70 else base/str(n)/first['attempt']
        assert digest(source/'journal.jsonl')==digest(path)
        doc = folder/f'out{n}.json'
        assert digest(doc)==digest(source/'result.json')==last['result']
        info=json.loads(doc.read_text())
        assert info['s4_unchanged'] and info['control_error']<=1e-12
        if n>=150 or folder in (X,Y):
            assert last['result'] in (folder/f'VERIFY{n}.md').read_text()
            if folder in (X,Y):
                def pinned(f):
                    if folder==Y and f=='../RESULTS.csv':
                        return pin3.hashlib.sha256(b''.join((Y/f).read_bytes().splitlines(keepends=True)[:24])).hexdigest()
                    return digest(folder/f)
                assert all(pinned(f)==v for f,v in first['files'].items())
        names = {event['name']:event['output'] for event in events if event['event']=='PAIR_AGREES'}
        count += len(info['candidates'])
        for k,r in info['candidates'].items():
            book = source/(k+'.npz')
            assert digest(book)==names[k]
            assert r['dsr']['N']==2964+count and r['n_sharpes']==900+count
            assert r['u6']['count']==154+count and not r['passes_numeric']
            yield index+k,book,info['ledger'][k]['main'],r
    assert count==380


def collect():
    output = []
    for label,book,ledger,r in records():
        origin = origins.get(label,label)
        n = int(origin[:-1])
        c,e = [r['controls'][k] for k in ('K0','K1')]
        d,z = c['trading_delta_pp'],e['trading_delta_pp']
        metrics = r['metrics']['main']['full']
        def normalized(k,h):
            return k['equal_exposure'][h]['delta_pp']
        def stress(k):
            return min(k[t][h] for t in shifts for h in parts)
        with np.load(book) as b:
            flow = (b['main_G'][-1765:]-b['main_C'][-1765:]).mean(1)*100
            cost = b['main_C'][-1765:].sum()*100/17
            idle = int((b['main_P'][-1765:].sum(1)==0).sum())
            assert abs(flow.sum()-ledger['total_pp'])<1e-8
        output.append(dict(candidate=label,origin=origin,current=label not in origins.values(),
                series=1+(n-70)//40,block=1+((n-70)%40)//4,targets=stamp(r),
                sufficient=not r['insufficient'],near=len(r['u6']['blocked']),
                projection=history149.hashes(book),fail='|'.join(r['fail']),**metrics,
                net=ledger['total_pp'],fee=cost,losses=flow[flow<0].sum(),cash=r['cash_pp'],
                idle=idle,joint=r['joint_loss'],closed=ledger['closed'],trimmed=ledger['without_top_5_pp'],
                delta=d['main']['full'],early=d['main']['h1'],late=d['main']['h2'],
                k1_early=z['main']['h1'],k1_late=z['main']['h2'],
                equal_early=normalized(c,'h1'),equal_late=normalized(c,'h2'),
                equal_k1_early=normalized(e,'h1'),equal_k1_late=normalized(e,'h2'),
                stress0=stress(d),stress1=stress(z),omit_year=min(c['omit_year_pp'].values()),
                omit_stock=min(c['omit_ticker_pp'].values()),q5=r['bootstrap']['q5'],
                negative=r['bootstrap']['nonpositive'],dsr=r['dsr']['dsr'],
                n=r['dsr']['N'],observed=r['n_sharpes']))
    frame = pd.DataFrame(output).set_index('candidate')
    assert frame.current.sum()==360 and frame[frame.current].origin.nunique()==360
    return frame


def chain(df):
    keep = df.targets.copy()
    counts = [int(keep.sum())]
    for fields in (['early','late'],['k1_early','k1_late'],
            ['equal_early','equal_late','equal_k1_early','equal_k1_late'],['stress0','stress1'],
            ['omit_year','omit_stock']):
        keep &= (df[fields]>0).all(1)
        counts.append(int(keep.sum()))
    keep &= df.near==0
    counts.append(int(keep.sum()))
    return counts,df[keep]


def describe(d):
    tag = d.targets&d.fail.str.contains('K0_omit_year')&d.fail.str.contains('K0_omit_ticker')
    print('n',len(d),'levels',*[int((d[k]>=v).sum()) for k,v in
            [('sharpe',.620),('ret',16.4),('dd',-34.90),('wr',51.60)]])
    print('goals K0 K1 normalized stress omit U6',chain(d)[0])
    print('basic coverage near positive both K0 K1 trim three distinct',
        d.sufficient.sum(),(d.near>0).sum(),(d.delta>0).sum(),
        ((d.early>0)&(d.late>0)).sum(),((d.k1_early>0)&(d.k1_late>0)).sum(),
        (d.trimmed>64.65810624874189).sum(),tag.sum(),d.projection.nunique())
    for col in ('delta','q5','negative','sharpe','dsr','fee','idle','joint'):
        y=d[col]
        print(col,y.idxmin(),round(y.min(),4),round(y.median(),4),y.idxmax(),round(y.max(),4))


if __name__=='__main__':
    df = collect()
    path = HERE/'CANDIDATES.csv'
    text = df.to_csv(float_format='%.12g',lineterminator='\n')
    if '--write' in sys.argv and not path.exists():
        with path.open('x') as out:
            out.write(text)
    if path.exists():
        assert path.read_text()==text
    used = df[df.current]
    for key,part in used.groupby('series'):
        print('series',key)
        describe(part)
    describe(used)
    print('same projections')
    for _,g in used.groupby('projection'):
        if len(g)>1:
            print(*g.index)
    third=used[used.series==3]
    for n,group in third.groupby('block'):
        print('block',n,group.targets.sum(),round(group.delta.median(),2),
              ((group.early>0)&(group.late>0)).sum(),(group.near>0).sum())
    print('sole bootstrap',*third.index[third.sufficient&(third.fail=='K0_bootstrap')])
    print(chain(third)[1][['delta','early','late','k1_early','k1_late','stress0','stress1',
          'omit_year','omit_stock','q5','negative']].sort_values('negative').round(3).to_string())
