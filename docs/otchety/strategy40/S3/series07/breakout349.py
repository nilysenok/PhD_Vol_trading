"""Descriptive decomposition of the 07 books and K0 contrasts, zero strategy calls."""
from pathlib import Path
import sys
import csv
import json
import numpy as np
import pandas as pd
import review349 as base

HERE=base.HERE
LOG=HERE/'logEP349.jsonl'
FIELDS=['state','trades','months','main_orders','main_held','main_fills']


def evidence():
    entries=list(map(json.loads,base.LOG.read_text().splitlines()))
    assert entries[1]['event']=='COMPLETE' and base.sources()==entries[0]['files']
    for name,pin in entries[1]['outputs'].items():
        assert pin==base.digest(HERE/name)
    names=['breakout349.py','test_s3_breakout349.py','BREAKOUT349.md','logHISTORY349.jsonl',
           'REVIEW.md','../series06/checks10/spans.py',*entries[1]['outputs']]
    names.extend(f'out{n}.json' for n in range(310,350))
    for args in (['ls-files','--error-unmatch'],['diff','--exit-code','HEAD']):
        base.subprocess.run(['git',*args,'--',*names],cwd=HERE,check=True,stdout=base.subprocess.DEVNULL)
    return {name:base.digest(HERE/name) for name in names}


def spans(events):
    # Both endpoints of an interval count as occupied.
    previous=-1
    separate=0
    for start,end in sorted(events,key=lambda x:x[1]):
        if start>previous:
            separate+=1
            previous=end
    right=-1
    groups=0
    for start,end in sorted(events):
        if start>right:
            groups+=1
        right=max(right,end)
    return separate,groups


def episode_frame(book,entries):
    trades={int(t)*17+int(j):(v,int(u),bool(edge)) for j,t,u,v,edge in book['trades']}
    assert len(trades)==len(book['trades'])
    state=book['state']
    early=state&~np.vstack((np.zeros((1,17),bool),state[:-1]))
    origins=[np.flatnonzero(col) for col in early.T]
    result={}
    for (j,serial),(start,val,life,width) in entries.items():
        first,exit_at,edge=trades[17*start+j]
        begin=origins[j][serial-1]
        end=begin+width-1
        assert begin<=start<=end+2
        q=begin-1
        # The breadth descriptor predates the signal episode.
        trend='unknown' if q<45 else int(state[q].sum())-int(state[q-45].sum())
        tag=trend if isinstance(trend,str) else ('growing' if trend>0 else 'flat' if trend==0 else 'shrinking')
        month=book['months'][start//9]
        result[(j,serial)]=dict(first=first,chain=val,repeat=val-first,start=start,
            end=end,begin=begin,edge=edge,length=width,life=life,breadth=tag,year=int(1970+month//12),
            group='short' if width<=45 else 'medium' if width<=180 else 'long')
    return pd.DataFrame.from_dict(result,orient='index')


def subsets(d):
    yield 'all',d
    for field in ('year','group','breadth'):
        yield from ((str(k),v) for k,v in d.groupby(field))
    for name,part in [('h1',d[d.year<2019]),('h2',d[d.year>=2019])]:
        yield name,part
        yield from ((name+'_'+k,v) for k,v in part.groupby('group'))


def split(df):
    result=[]
    for group,d in subsets(df):
        negative=d['first']<=0
        finished=~d['edge']
        intervals=spans(list(zip(d.begin,d.end)))
        result.append(dict(group=group,n=len(d),first_loss=int(negative.sum()),
            realized_loss=int((negative&finished).sum()),first_edges=int(d.edge.sum()),
            full_loss=int((d.chain<=0).sum()),recovered=int((negative&(d.chain>0)).sum()),
            lost=int((~negative&(d.chain<=0)).sum()),primary=d['first'].sum(),extra=d.repeat.sum(),
            total=d.chain.sum(),gross_positive=d.chain.clip(lower=0).sum(),
            largest3=d.chain.nlargest(3).sum(),separate=intervals[0],components=intervals[1]))
    return result


def compare(x,h):
    assert set(x.index).issubset(set(h.index))
    rows=[]
    for group,d in subsets(h):
        y=x.reindex(d.index)
        match=y.start.notna()
        later=y.start>d.start
        assert (y.loc[match,'start']>=d.loc[match,'start']).all()
        def gap(key,mask):
            return y.loc[mask,key].sum()-d.loc[mask,key].sum()
        change=gap('chain',match)-d.loc[~match,'chain'].sum()
        rows.append(dict(group=group,missed=int((~match).sum()),late=int(later.sum()),
          avoid=int((~match&(d.chain<=0)).sum()),lost=int((~match&(d.chain>0)).sum()),
          missed_money=-d.loc[~match,'chain'].sum(),delayed_first=gap('first',later),
          delayed_chain=gap('chain',later),unchanged_hour=gap('first',match&~later),
          extra=gap('repeat',match),total=change))
    return rows


def months(coverage):
    x=np.array([v if flag else 0. for flag,v in zip(coverage['affected'],coverage['series'])])
    assert len(x) in (36,48) and np.isfinite(x).all()
    return dict(total=x.sum(),positive=int((x>0).sum()),zero=int((x==0).sum()),
            min=x.min(),p10=np.quantile(x,.10),median=np.median(x),p90=np.quantile(x,.90),
            max=x.max(),top3=np.sort(x)[-3:].sum(),negative=x[x<0].sum(),gains=x[x>0].sum())


def derive():
    from tables7 import load
    from checks10.spans import describe
    funding=pd.read_csv(HERE/'SPANS349.csv',index_col=0)
    episodes=pd.read_csv(HERE/'EPISODES349.csv',index_col=0)
    cash=pd.read_csv(HERE/'CANDIDATES.csv',index_col=0)
    sets,diffs,distributions=[],[],[]
    anchor=None
    for n in range(310,350):
        books=load(n,fields=FIELDS)
        info=json.loads((HERE/f'out{n}.json').read_text())
        def frame(k):
            return episode_frame(books[k],describe(books[k])[0])
        h=frame('H')
        if anchor is None:
            anchor=h
            sets.extend(dict(name='H',**r) for r in split(h))
        else:
            pd.testing.assert_frame_equal(h,anchor)
        for key in 'ABC':
            label=str(n)+key
            x=frame(key)
            rows=compare(x,h)
            sp=funding.loc[label].set_index('ref').loc[key]
            ep=episodes.loc[label]
            a=rows[0]
            assert abs(a['total']-(sp.total1+sp.total2))<1.e-7
            assert a['late']==ep.npost and a['missed']==ep.nomit
            assert abs(a['delayed_first']-ep.post)<.00051
            assert abs(a['extra']-(ep.rep+h.loc[~h.index.isin(x.index),'repeat'].sum()))<.0011
            sets.extend(dict(name=label,**r) for r in split(x))
            diffs.extend(dict(name=label,**r) for r in rows)
            ref=info['candidates'][key]['controls']['K0']['coverage']
            for tag,part in [('h1','early'),('h2','late')]:
                values=months(ref[tag])
                assert abs(values['total']-cash.at[label,part])<1.e-7
                distributions.append(dict(name=label,half=tag,**values))
    return {key:pd.DataFrame(rows).to_csv(float_format='%.12g',lineterminator='\n',index=False)
            for key,rows in [('LIFE349.csv',sets),('CHANGE349.csv',diffs),('MONTH349.csv',distributions)]}


def main(write):
    files=evidence()
    if write:
        with LOG.open('x') as out:
            base.write(out,'START',files=files,trials=0)
            try:
                tables=derive()
                assert evidence()==files
                outputs={}
                for name,text in tables.items():
                    path=HERE/name
                    with path.open('x') as f:
                        f.write(text)
                    outputs[name]=base.digest(path)
                base.write(out,'COMPLETE',outputs=outputs,trials=0)
            except BaseException as e:
                base.write(out,'STOP',error=repr(e))
                raise
    else:
        start,end=map(json.loads,LOG.read_text().splitlines())
        assert start['event']=='START' and files==start['files'] and end['event']=='COMPLETE'
        for name,text in derive().items():
            assert text==(HERE/name).read_text() and base.digest(HERE/name)==end['outputs'][name]
    print('PASS',base.digest(LOG))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    main(bool(sys.argv[1:]))
