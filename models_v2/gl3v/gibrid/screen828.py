"""K827. Independent preliminary tables before any new evaluation."""
from hashlib import sha256
import sys
import io
import os
import numpy as np
import pandas as pd
from .screen591 import ROOT,guard,metrics
from .screen614 import evaluate
from .screen686 import pack
from . import queue796
from .screen777 import inputs,blocks,cache621
from .screen820 import recover
from .screen824 import score,decide
from .screen823 import frozen
from . import queue824 as legacy
from . import pair591 as p,queue815 as grid,queue820 as prior,queue821 as old
from . import queue828 as r,queue746 as train,screen769

DIR=ROOT/'early_828'


def branch(tag,yr,book,refs,out,previous,history,release=False,buffer=None):
    frame,names,dates,_,_=inputs(tag,yr)
    past=[];mornings=[]
    checks=pd.read_csv(ROOT/'early_823'/'personal.csv').set_index(['branch','block','h','ticker'])
    supports=pd.read_csv(ROOT/'early_823'/'support.csv').set_index(['branch','block','h'])
    for block in blocks(yr):
        b=str(block)
        start,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        panel=frame[frame.date<=pd.Timestamp(end)]
        s=dates[(dates>=start)&(dates<=end)]
        bases=[book[tag,b,h] for h in prior.H]
        x,codes=prior.build(panel,names,s,grid.history(panel,names,s)[-1].sum(-1)>=9)
        sha=sha256(codes.tobytes()).hexdigest();ok=codes[:,:,30]==1
        prepared=old.observations(past,start,x,ok)
        trials=[old.train(prepared,z,names) for z in range(3)]
        info=prepared[0][0]
        if past:
            ds,v,idx,raw,rho=map(np.concatenate,zip(*past))
            origins,allx,allok=map(np.concatenate,zip(*mornings))
            positions=np.searchsorted(origins,ds)
            transformed=np.stack([r.transform(raw[idx==j],allx[:,j],allok[:,j]) for j in range(17)],axis=1)
            design=prepared[-1][3].clip(-1,1)
            np.testing.assert_allclose(transformed[positions,idx],design,rtol=0.,atol=1.e-10)
        else:
            idx=ds=np.empty(0,int);v=np.empty((0,3),dtype='datetime64[D]')
            design=np.empty((0,3));rho=np.empty((0,3))
        issued=[]
        for z,h in enumerate(prior.H):
            key=dict(branch=tag,block=b,h=h);k=(tag,b,h)
            meta,people,supported,_=trials[z]
            expected=previous.loc[k]
            assert sha==expected.sha256==refs.loc[k,'sha256']
            for field,value in meta.items():assert expected[field]==value,(k,field)
            pd.testing.assert_frame_equal(pd.DataFrame(people).set_index('ticker'),history.loc[k],rtol=1.e-11,atol=1.e-11)
            active=np.array([row['active'] for row in people],bool)
            eligible0=legacy.fit(design,idx,rho[:,z],v[:,z],active)[2]
            eligible=int((eligible0>=22).sum())
            supported_before=supports.loc[k]
            allowed=bool(active.any() and eligible>=9 and min(supported_before.Q,supported_before.X)>=9)
            use=active&allowed
            alt=r.center(transformed,allok&active)[0][positions,idx] if past else design
            fitted=[]
            for keyrule,z0 in zip('QX',[design,alt]):
                export=DIR/f'{tag}_{b}_{h}_{keyrule}.npz'
                if release:
                    frozenfit=np.load(export)
                    for field,value in [('x',z0),('i',idx),('r',rho[:,z]),('v',v[:,z]),('active',use)]:
                        np.testing.assert_array_equal(frozenfit[field],value)
                    _,groups,counts=r.problem(z0,idx,rho[:,z],v[:,z],use)
                    fit=(np.full(17,22.),frozenfit['beta'],counts,groups,float(frozenfit['loss']),float(frozenfit['gap']))
                else:
                    fit=r.fit(z0,idx,rho[:,z],v[:,z],use)
                    with export.open('xb') as f:
                        np.savez_compressed(f,x=z0,i=idx,r=rho[:,z],v=v[:,z],active=use,beta=fit[1],loss=fit[4],gap=fit[5])
                fitted.append(fit)
                out['train'].append(dict(**key,rule=keyrule,days=fit[3],delta=fit[4],bound=fit[5]))
            q,xq=[f[1] for f in fitted]
            numbers=[int((np.linalg.norm(t,axis=1)>1.e-12).sum()) for t in (q,xq,q-xq)]
            ready=int(expected.ready)
            out['support'].append(dict(**key,**info,eligible=eligible,q=numbers[0],x=numbers[1],different=numbers[2],ready=ready,active=int(allowed and min(numbers)>=9 and ready==17),sha256=sha))
            for j,name in enumerate(names):
                row=dict(**key,ticker=name,rows=eligible0[j])
                for label,fit in zip('QX',fitted):
                    row[label+'H']=fit[0][j]
                    row.update({label+c:val for c,val in zip('KGE',fit[1][j])})
                out['history'].append(row)
            if release:
                current=r.issue(bases[z]['L_J'],prepared[2],ok&use,[q,xq])
                issued.append(current)
                with (DIR/f'issue_{tag}_{b}_{h}.npz').open('xb') as f:
                    np.savez_compressed(f,f=bases[z]['L_J'],x=prepared[2],ok=ok&use,q=q,xx=xq,
                                        **current)
        labels=[p.labels(panel,s,names,h) for h in prior.H]
        if release:
            for z,h in enumerate(prior.H):
                key=dict(branch=tag,block=b,h=h)
                base={rule:bases[z][rule] for rule in ['B','XP','T0','C_J','L_J']}
                previous_issue,_=old.issue(trials[z][-1],names,bases[z]['L_J'])
                base.update({rule:previous_issue[rule] for rule in 'DR'})
                with (DIR/f'evaluate_{tag}_{b}_{h}.npz').open('xb') as f:
                    np.savez_compressed(f,s=s,y=labels[z][0],names=names,**base,**issued[z])
                score(key,out,issued[z],base,s,names,panel,labels[z][0],b==str(yr),buffer,ok&np.array([a['active'] for a in trials[z][1]],bool))
        if b!=str(yr):
            mask=ok&np.logical_and.reduce([train.trainmask(names,*a) for a in labels])
            d,i=np.where(mask)
            v1,v5,v22=[v[mask] for _,v in labels]
            assert ((s[d]<v1)&(v1<v5)&(v5<v22)&(v22<=end)).all()
            rho=np.column_stack([y[mask]/a['L_J'][mask] for (y,_),a in zip(labels,bases)])
            past.append((s[d],np.column_stack([v1,v5,v22]),i,x[mask],rho))
            mornings.append((s,x,ok))
        print(tag,b,flush=True)



def preflight(release=False):
    # Diagnostic-only replacement for legacy 24-field/three-mechanism guard:
    # one frozen objective, no evaluated panels, no three-mechanism search.
    repo=ROOT.parents[2]
    assert repo.name=='PhD_Vol_trading_gl3v_gibrid'
    import subprocess
    assert subprocess.check_output(['git','branch','--show-current'],cwd=repo).strip()==b'gl3-v-gibrid'
    for path in (ROOT/'kartochki/K831_krug828.md',ROOT/'deep_827/ANALIZ.md'):
        committed=subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(repo))],cwd=repo)
        assert committed.strip()==path.read_bytes().strip()
    if release:
        import json
        validation=json.loads((ROOT/'review_828/validation.json').read_text())
        assert validation['passed'] and validation['tasks']==108
        assert not list(DIR.glob('issue_*'))
    else:
        assert not list(DIR.glob('*'))


def main():
    release='--release' in sys.argv
    preflight(release)
    DIR.mkdir(exist_ok=True)
    old=frozen('support.csv','287953b4bcc4044e0aa672e4e168049cd8b803d2cb0dd0f85b9a4cbe65603f63')
    hist=frozen('history.csv','233c01373a095bcf65313f059fce87bc03bd20c97bacabd41ad3defe6b4d03ad',['ticker'])
    book,refs=recover()
    out=dict(support=[],history=[],train=[])
    buffer=io.BytesIO()
    if release:out.update({k:[] for k in ('ledger','groups','effects','days','counts')})
    for tag,yr in cache621.ENDS.items():branch(tag,yr,book,refs,out,old,hist,release,buffer)
    if release:out['decision']=list(decide({k:pd.DataFrame(a) for k,a in out.items()}))
    for name,rows in out.items():
        table=pd.DataFrame(rows)
        contents=table.to_csv(index=False).encode()
        path=DIR/(name+'.csv')
        if release and name in ('support','history','train'):
            assert path.read_bytes()==contents
        else:
            with path.open('xb') as f:f.write(contents)
    if release:
        with (DIR/'stream.bin').open('xb') as f:f.write(buffer.getvalue())


if __name__=='__main__':main()
