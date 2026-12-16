"""K809. Level-aligned donors with a calendar control."""
from hashlib import sha256
import io
import os
import subprocess
import sys
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,metrics
from .screen686 import blocks,pack
from .screen614 import evaluate
from .screen769 import gates
from . import cache621,queue806 as r,pair591 as p,screen777

DIR=ROOT/'early_806'


def decide(tab,ledger,groups):
    for (tag,h),rows in tab.groupby(['branch','h']):
        data=ledger[(ledger.branch==tag)&(ledger.h==h)]
        g=groups[(groups.branch==tag)&(groups.h==h)&(groups.axis=='ticker')]
        for k,rivals in [('A','ILW'),('U','IVW'),('C','IWAUT')]:
            def win(z):
                refs=['XP',k+'F_X',k+'D_X']+[q+'R_X' for q in rivals]
                return (z[k+'R_X']+1.e-12<z[refs].min(axis=1))&(z[k+'R_B']+1.e-12<z.B)
            passed=rows.set_index('block').active.astype(bool)
            passed &= win(data.pivot(index='block',columns='rule',values='loss'))
            names=int(win(g.pivot(index='key',columns='rule',values='dq')).sum())
            for metric in ('rmse','mae'):
                w=data.pivot(index='block',columns='rule',values=metric)
                passed &= w[k+'R_X']<=w.XP
            q=passed.index.str.contains('Q')
            victories=int(passed[q].sum())
            outer=int(passed[~q].item())
            yield dict(branch=tag,h=h,rule=k,wins=victories,outer=outer,names=names,
                       passed=int(victories*4>=3*q.sum() and outer and names>=9))


def release(out,buf,key,base,names,s,frame,external,enabled,scales):
    B,X=base['B'],base['XP']
    forecasts=base.copy()
    steps={}
    assert tuple(forecasts)==cache621.PARENTS
    for j,k in enumerate(r.RULES):
        actions,counts=r.generate(B,X,scales[:,j],enabled)
        for u,name in enumerate(names):
            below,inside,above,restricted=counts[u]
            out['params'].append(dict(**key,signal=k,ticker=name,enabled=int(enabled[u]),m=scales[u,j],
                                      below=below,inside=inside,above=above,restricted=restricted))
        for op,d in zip('RFD',actions):
            steps[k+op]=d
            for q,f in [('B',B),('X',X)]:
                g=f/(1+f*d)
                assert (g>0).all() and np.isfinite(g).all()
                forecasts[k+op+'_'+q]=g
    signatures={k:pack(buf,f) for k,f in forecasts.items()}
    y,_=p.labels(frame,s,names,key['h'])
    table=dict(ledger=[],groups=[])
    evaluate(names,s,external,y,forecasts,p.query(frame,s,names)['t'],signatures,table)
    for k,rows in table.items():
        out[k].extend(dict(**key,**a) for a in rows)
    print('ledger in memory',key,len(out['ledger']),flush=True)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    mask=y>0
    w=np.broadcast_to(1/(17*mask.sum(0)),mask.shape)[mask]
    if external:
        for rule in ['AR','UR','CR']:
            cand=rule+'_X'
            q=metrics(y,forecasts[cand])[0]
            vals={}
            for ref,label in [('XP','xp'),('IR_X','own')]:
                delta=(metrics(y,forecasts[ref])[0]-q)/(17*mask.sum(0))
                vals[label]=delta.sum(1)
                assert abs(vals[label].sum()-loss[ref]+loss[cand])<1.e-11
            out['days'].extend(dict(**key,rule=rule,date=str(day),xp=xp,own=own)
                               for day,xp,own in zip(s,vals['xp'],vals['own']))
    for k,d in steps.items():
        u=np.log1p(X[mask]*d[mask])
        v=np.log1p(B[mask]*d[mask])
        slope=y[mask]*d[mask]
        log=(w*u).sum()
        linear=(w*slope).sum()
        bridge=(w*(u-v)).sum()
        secure=(w*(np.minimum(u,v)-slope)).sum()
        gx,gb=loss['XP']-loss[k+'_X'],loss['B']-loss[k+'_B']
        assert abs(gx-log+linear)<1.e-11 and abs(gb-gx+bridge)<1.e-11
        assert abs(min(gx,gb)-secure-((w*abs(u-v)).sum()-abs(bridge))/2)<1.e-11
        out['effects'].append(dict(**key,rule=k,log=log,linear=linear,bridge=bridge,secure=secure))


def run(check,issue):
    guard(804,check,806)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q',*[f'tests/gl3v_gibrid/test_queue{n}.py'
                    for n in range(801,807)]],check=True)
    out=dict(support=[],personal=[],network=[])
    pre={'support':54,'personal':918,'network':14688,'gate':6}
    if issue:
        for name in pre:
            path=DIR/(name+'.csv')
            ref=subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                        cwd=ROOT.parents[2])
            assert path.read_bytes()==ref
        gate=pd.read_csv(DIR/'gate.csv')
        assert len(gate)==6 and gate.passed.eq(1).all()
        out.update(ledger=[],groups=[],effects=[],params=[],days=[])
    prior=ROOT/'early_804'
    for k,digest in [('personal','3ca79e6ea3ef0499c11f8a15fe5f0149f704020b9b12316619d33d2848092da6'),
                     ('decision','40b2f31f1f4c1718f81fdda67770ceeff1715bf7de2cbfd49fb2490e9dd215c0')]:
        assert sha256((prior/(k+'.csv')).read_bytes()).hexdigest()==digest
    ready=pd.read_csv(prior/'decision.csv')
    assert len(ready[ready.rule=='JG'])==6 and ready[ready.rule=='JG'].passed.eq(1).all()
    parent=pd.read_csv(prior/'personal.csv',dtype={'block':str},float_precision='round_trip')
    personal=parent[parent.source=='G'].set_index(['branch','block','h','ticker'])
    buf=io.BytesIO()
    file=ROOT/'early_801/ledger.csv'
    assert sha256(file.read_bytes()).hexdigest()=='dab0562f705ca0e021efe5d987f7b26f783568bd6b77ea560113f19c67888c78'
    ref=pd.read_csv(file,dtype={'block':str},usecols=['branch','block','h','rule','sha256'])
    index=ref.set_index(['branch','block','h','rule'])
    for tag,yr in cache621.ENDS.items():
        panel,names,dates,_,book=screen777.inputs(tag,yr)
        bases,_=cache621.load(tag)
        history={h:[] for h in (1,5,22)}
        for block in blocks(yr):
            cut,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
            at=np.flatnonzero((dates>=cut)&(dates<=end))
            s=dates[at]
            frame=panel[panel.date<=pd.Timestamp(end)]
            external=str(block)==str(yr)
            for pos in [0,len(at)-1]:
                past=panel[panel.date<pd.Timestamp(s[pos])]
                np.testing.assert_array_equal(p.query(past,s[[pos]],names)['B'][0],book[at[pos],:,0])
            for h,old in history.items():
                key=dict(branch=tag,block=str(block),h=h)
                base=bases[tag,h,str(block)]
                B,X=base['B'],base['XP']
                for label,a in [('B',B),('XP',X)]:
                    assert sha256(a.astype('<f8').tobytes()).hexdigest()==index.loc[(tag,str(block),h,label),'sha256']
                info,rows=r.support(old,cut,names)
                for rec in rows:
                    dat=personal.loc[(tag,str(block),h,rec['ticker'])]
                    assert dat['n']==rec['n'] and dat['ok']==rec['ok']
                    for col in ('H','minus','plus'):
                        assert abs(dat[col]-rec[col])<=1.e-11*max(1,abs(dat[col]))
                out['support'].append(dict(**key,**info))
                out['personal'].extend(dict(**key,**row) for row in rows)
                network,links=r.network(old,cut,names,info['active'])
                out['network'].extend(dict(**key,**row) for row in links)
                if issue:
                    enabled=np.array([info['active'] and x['ok'] for x in rows],bool)
                    scales=r.ratios(*network)
                    if enabled.all():
                        _,_,ix,z=map(np.concatenate,zip(*old))
                        direct=[(22+z[ix==i].sum())/(22+(ix==i).sum()) for i in range(17)]
                        np.testing.assert_allclose(scales[:,3],direct,rtol=1.e-11)
                    release(out,buf,key,base,names,s,frame,external,enabled,scales)
                y,v=p.labels(frame,s,names,h)
                for j,name in enumerate(names):
                    axis=frame[frame.ticker==name].date.to_numpy('datetime64[D]')
                    ix=axis.searchsorted(s)
                    good=(ix+h<len(axis))&(s==axis[ix.clip(max=len(axis)-1)])
                    np.testing.assert_array_equal(good,~np.isnat(v[:,j]))
                    np.testing.assert_array_equal(axis[ix[good]+h],v[good,j])
                if not external:
                    mask=r.old.trainmask(names,y,v)
                    u,i=np.where(mask)
                    old.append((s[u],v[mask],i,y[mask]/np.sqrt(B[mask]*X[mask])))
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for a in result.values():
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    result['gate']=pd.DataFrame(gates(result['support']))
    assert all(len(result[k])==n for k,n in pre.items())
    if issue:
        assert len(result['ledger'])==2862 and len(result['effects'])==1296 and len(result['params'])==7344
        result['decision']=pd.DataFrame(decide(result['support'],result['ledger'],result['groups']))
        assert len(result['decision'])==18
    DIR.mkdir(exist_ok=True)
    for key,t in result.items():
        path=DIR/(key+'.csv')
        data=t.to_csv(index=False).encode()
        if check or issue and key in pre:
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
