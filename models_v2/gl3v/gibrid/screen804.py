"""K807. Only prior quarters. No issuance or historical oracle."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import cache621,queue804 as r,pair591 as p

DIR=ROOT/'early_804'


def decisions(summary,detail):
    for (tag,h),tab in summary.groupby(['branch','h']):
        q=tab.block.str.contains('Q')
        for k in ('JG','JB','JU','B','S'):
            if k.startswith('J'):
                d=detail[(detail.branch==tag)&(detail.h==h)&(detail.source==k[1])]
                ok=(tab[k[1]]>=9)&(tab.block.map(d.groupby('block').n.min())>=22)
            elif k=='B':
                ok=(tab.gm>=0)&(tab.gm+tab.gp>tab.bm+tab.bp)
            else:
                ok=tab.stable>=69
            wins=int(ok[q].sum())
            outer=int(ok[~q].item())
            yield dict(branch=tag,h=h,rule=k,wins=wins,outer=outer,
                       passed=int(wins*4>=3*q.sum() and outer))


def branch(tag,yr,ref,out):
    frame=source(f'{yr}-12-31')
    frame=frame[frame.date<pd.Timestamp(f'{yr}-01-01')]
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    arch,_=cache621.load(tag)
    history={h:{k:[] for k in 'GBU'} for h in (1,5,22)}
    for block in [pd.Period('2014Q4')]+blocks(yr):
        start,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        if str(block)!='2014Q4':
            for h,old in history.items():
                key=dict(branch=tag,block=str(block),h=h)
                detail,pairs,summary=r.measure(old,start,names)
                out['personal'].extend(dict(**key,**a) for a in detail)
                out['pairs'].extend(dict(**key,**a) for a in pairs)
                out['summary'].append(dict(**key,**summary))
        if str(block)==str(yr):
            break
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        B=p.query(panel,s,names)['B']
        assert np.isfinite(B).all() and (B>0).all()
        for pos in [0,len(s)-1]:
            prefix=panel[panel.date<pd.Timestamp(s[pos])]
            np.testing.assert_array_equal(p.query(prefix,s[[pos]],names)['B'][0],B[pos])
        for h,old in history.items():
            y,v=p.labels(panel,s,names,h)
            for j,name in enumerate(names):
                dates=panel[panel.ticker==name].date.to_numpy('datetime64[D]')
                ix=dates.searchsorted(s)
                ok=(ix+h<len(dates))&(s==dates[ix.clip(max=len(dates)-1)])
                np.testing.assert_array_equal(ok,~np.isnat(v[:,j]))
                np.testing.assert_array_equal(dates[ix[ok]+h],v[ok,j])
            mask=r.old.trainmask(names,y,v)
            a,i=np.where(mask)
            clock=s[a],v[mask],i
            old['U'].append((*clock,y[mask]/B[mask]))
            if str(block)!='2014Q4':
                book=arch[tag,h,str(block)]
                X=book['XP']
                np.testing.assert_array_equal(B,book['B'])
                for label,data in [('B',B),('XP',X)]:
                    assert sha256(data.astype('<f8').tobytes()).hexdigest()==ref.loc[(tag,str(block),h,label),'sha256']
                old['G'].append((*clock,y[mask]/np.sqrt(B[mask]*X[mask])))
                old['B'].append(old['U'][-1])


def run(check):
    guard(804,check,804)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue804.py'],check=True)
    file=ROOT/'early_801/ledger.csv'
    assert sha256(file.read_bytes()).hexdigest()=='dab0562f705ca0e021efe5d987f7b26f783568bd6b77ea560113f19c67888c78'
    keys=['branch','block','h','rule']
    ref=pd.read_csv(file,dtype={'block':str},usecols=keys+['sha256']).set_index(keys)
    out=dict(personal=[],pairs=[],summary=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,ref,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for a in result.values():
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    result['decision']=pd.DataFrame(decisions(result['summary'],result['personal']))
    assert [len(t) for t in result.values()]==[2754,7344,54,30]
    DIR.mkdir(exist_ok=True)
    for key,t in result.items():
        path=DIR/(key+'.csv')
        data=t.to_csv(index=False).encode()
        if check:
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print(key,len(t),sha256(data).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
