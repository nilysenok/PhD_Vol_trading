"""K804. Balance on the issue set. Score only after sealed preflight."""
from hashlib import sha256
import io
import os
import subprocess
import sys
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks,pack
from .screen614 import evaluate
from .screen777 import gates
from . import cache621,queue801 as r,pair591 as p,screen777

DIR=ROOT/'early_801'


def decide(tab,ledger,groups):
    for (tag,h),rows in tab.groupby(['branch','h']):
        data=ledger[(ledger.branch==tag)&(ledger.h==h)]
        g=groups[(groups.branch==tag)&(groups.h==h)&(groups.axis=='ticker')]
        for k in 'ACT':
            others=r.CHECKS[k]
            def win(z):
                refs=['XP',k+'N_X',k+'R_X']+[q+'P_X' for q in others]
                return ((z[k+'P_X']+r.EPS<z[refs].min(axis=1))&
                        (z[k+'P_B']+r.EPS<z[['B',k+'N_B']].min(axis=1)))
            active=rows.pivot(index='block',columns='signal',values='active')
            passed=active[list(k+others)].astype(bool).all(axis=1)
            passed &= win(data.pivot(index='block',columns='rule',values='loss'))
            names=int(win(g.pivot(index='key',columns='rule',values='dq')).sum())
            for metric in ('rmse','mae'):
                w=data.pivot(index='block',columns='rule',values=metric)
                passed &= w[k+'P_X']<=w.XP
            q=passed.index.str.contains('Q')
            victories=int(passed[q].sum())
            outer=int(passed[~q].item())
            yield dict(branch=tag,h=h,rule=k,wins=victories,outer=outer,names=names,
                       passed=int(victories*4>=3*q.sum() and outer and names>=9))


def release(out,buf,key,base,data,names,s,frame,external):
    d,H,_,_=data
    B,X=base['B'],base['XP']
    forecasts=base.copy()
    assert tuple(forecasts)==cache621.PARENTS
    for j,k in enumerate(r.RULES):
        for i,op in enumerate('PNR'):
            for q,f in [('B',B),('X',X)]:
                g=f/(1+f*d[:,:,j,i])
                assert (g>0).all() and np.isfinite(g).all()
                forecasts[k+op+'_'+q]=g
    signatures={k:pack(buf,f) for k,f in forecasts.items()}
    y,v=p.labels(frame,s,names,key['h'])
    for j,name in enumerate(names):
        axis=frame[frame.ticker==name].date.to_numpy('datetime64[D]')
        ix=axis.searchsorted(s)
        good=(ix+key['h']<len(axis))&(s==axis[ix.clip(max=len(axis)-1)])
        np.testing.assert_array_equal(good,~np.isnat(v[:,j]))
        np.testing.assert_array_equal(axis[ix[good]+key['h']],v[good,j])
    table=dict(ledger=[],groups=[])
    evaluate(names,s,external,y,forecasts,p.query(frame,s,names)['t'],signatures,table)
    for k,rows in table.items():
        out[k].extend(dict(**key,**a) for a in rows)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    print('ledger in memory',key,len(out['ledger']),flush=True)
    for j,k in enumerate(r.RULES):
        row=r.moments(y,B,X,d[:,:,j,0],H[:,:,j,0])
        for q,f in [('B','B'),('X','XP')]:
            for op,sign in [('P',1),('N',-1)]:
                gain=loss[f]-loss[k+op+'_'+q]
                assert abs(gain-sign*row['odd_'+q]+row['cost_'+q])<1.e-11
        out['effects'].append(dict(**key,signal=k,**row))


def run(check,issue):
    guard(801,check,801)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue801.py'],check=True)
    out=dict(support=[])
    if issue:
        for name in ('support','gate'):
            path=DIR/(name+'.csv')
            ref=subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                        cwd=ROOT.parents[2])
            assert path.read_bytes()==ref
        gate=pd.read_csv(DIR/'gate.csv')
        assert len(gate)==30 and gate.passed.eq(1).all()
        out.update(ledger=[],groups=[],effects=[])
    buf=io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        panel,names,dates,_,book=screen777.inputs(tag,yr)
        bases,_=cache621.load(tag)
        for block in blocks(yr):
            end=np.datetime64(block.end_time,'D')
            at=np.flatnonzero((dates>=np.datetime64(block.start_time,'D'))&(dates<=end))
            s=dates[at]
            for j,h in enumerate(r.H):
                key=dict(branch=tag,block=str(block),h=h)
                base=bases[tag,h,str(block)]
                B,X=base['B'],base['XP']
                np.testing.assert_array_equal(book[at,:,j+1],X)
                data=r.actions(book[at],h)
                for pos in [0,len(at)-1]:
                    pre=book[:at[pos]+1].copy()
                    test=r.actions(pre[-1:],h)
                    for a,b in zip(test[:2],data[:2]):
                        np.testing.assert_allclose(a[0],b[pos],rtol=1.e-12,atol=1.e-14)
                    past=panel[panel.date<pd.Timestamp(s[pos])]
                    np.testing.assert_array_equal(p.query(past,s[[pos]],names)['B'][0],B[pos])
                out['support'].extend(dict(**key,**a) for a in r.support(np.maximum(B,X),data))
                if issue:
                    release(out,buf,key,base,data,names,s,panel[panel.date<=pd.Timestamp(end)],str(block)==str(yr))
        print(tag,yr,flush=True)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for a in result.values():
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    result['gate']=pd.DataFrame(gates(result['support']))
    assert len(result['gate'])==30 and len(result['support'])==270
    if issue:
        assert len(result['ledger'])==1890 and len(result['effects'])==270
        result['decision']=pd.DataFrame(decide(result['support'],result['ledger'],result['groups']))
        assert len(result['decision'])==18
    DIR.mkdir(exist_ok=True)
    for key,t in result.items():
        path=DIR/(key+'.csv')
        data=t.to_csv(index=False).encode()
        if check or issue and key in ('support','gate'):
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print(key,len(t),sha256(data).hexdigest())
    if issue:
        data=buf.getvalue()
        row=f'<f8 C {len(data)} {sha256(data).hexdigest()}\n'
        path=DIR/'storage.txt'
        if check:
            assert path.read_text()==row
        else:
            with path.open('x') as f:
                f.write(row)
        print(row.strip())
        return data


if __name__=='__main__':
    if '--stream' in sys.argv:
        assert '--check' in sys.argv and '--release' in sys.argv
        with os.fdopen(os.dup(1),'wb') as out:
            os.dup2(2,1)
            out.write(run(True,True))
    else:
        run('--check' in sys.argv,'--release' in sys.argv)
