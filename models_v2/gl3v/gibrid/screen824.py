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
from .screen823 import frozen
from . import pair591 as p,queue815 as grid,queue820 as prior,queue821 as old
from . import queue824 as r,queue746 as train,screen769

DIR=ROOT/'early_824'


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
            eligible0=r.fit(design,idx,rho[:,z],v[:,z],active)[2]
            eligible=int((eligible0>=22).sum())
            supported_before=supports.loc[k]
            allowed=bool(active.any() and eligible>=9 and min(supported_before.Q,supported_before.X)>=9)
            use=active&allowed
            alt=r.center(transformed,allok&active)[0][positions,idx] if past else design
            fitted=[]
            for keyrule,z0 in zip('QX',[design,alt]):
                fit=r.fit(z0,idx,rho[:,z],v[:,z],use)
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
        labels=[p.labels(panel,s,names,h) for h in prior.H]
        if release:
            for z,h in enumerate(prior.H):
                key=dict(branch=tag,block=b,h=h)
                base={rule:bases[z][rule] for rule in ['B','XP','T0','C_J','L_J']}
                previous_issue,_=old.issue(trials[z][-1],names,bases[z]['L_J'])
                base.update({rule:previous_issue[rule] for rule in 'DR'})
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


def score(key,out,new,base,s,names,panel,y,annual,buffer,active):
    forecasts={**base,**new}
    hashes={rule:pack(buffer,f) for rule,f in forecasts.items()}
    tables=dict(ledger=[],groups=[])
    evaluate(names,s,annual,y,forecasts,p.query(panel,s,names)['t'],hashes,tables)
    for name,rows in tables.items():out[name].extend(dict(**key,**a) for a in rows)
    for rule in r.RULES:
        shift=np.log(new[rule]/base['L_J'])
        out['effects'].append(dict(**key,rule=rule,**queue796.effects(y,base['L_J'],shift)))
        if annual:
            use=(abs(np.log(new[rule]/base['L_J']))>1.e-12)
            # Number of groups is defined before any outcome mask.
            valid=active.sum(1)>=10
            out['counts'].append(dict(**key,rule=rule,changed=int(use.sum()),origins=int(valid.sum()),maxlog=float(abs(shift).max()),sumshift=float(abs(new[rule].sum(1)/base['L_J'].sum(1)-1).max())))
            q=metrics(y,new[rule])[0]
            parent='R' if rule=='Q' else 'Q'
            own=forecasts[parent]
            scale=17*(y>0).sum(0)
            gain=((metrics(y,base['L_J'])[0]-q)/scale).sum(1)
            personal=((metrics(y,own)[0]-q)/scale).sum(1)
            out['days'].extend(dict(**key,rule=rule,date=str(d),base=a,own=b) for d,a,b in zip(s,gain,personal))


def decide(result):
    a,g=result['ledger'],result['groups']
    support=result['support']
    for (branch,h),t in support.groupby(['branch','h']):
        sub=a[(a.branch==branch)&(a.h==h)]
        names=g[(g.branch==branch)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for rule in r.RULES:
            refs=['XP','T0','C_J','L_J','D','R']+([] if rule=='Q' else ['Q'])
            losses=sub.pivot(index='block',columns='rule',values='loss')
            win=t.set_index('block').active.astype(bool)&(losses[rule]+1.e-12<losses[refs].min(1))
            for field in ('mae','rmse'):
                vals=sub.pivot(index='block',columns='rule',values=field)
                win&=(vals[rule]<=vals.XP)&(vals[rule]<=vals.L_J)
            quarters=win.index.str.contains('Q')
            n=int((names[rule]+1.e-12<names[refs].min(1)).sum())
            wins=int(win[quarters].sum());outer=int(win[~quarters].item())
            yield dict(branch=branch,h=h,rule=rule,wins=wins,outer=outer,names=n,passed=int(wins*4>=quarters.sum()*3 and outer and n>=9))


def run(check,release=False):
    guard(822,check,824)
    if release:
        assert pd.read_csv(DIR/'gate.csv').passed.eq(1).all()
    old=frozen('support.csv','287953b4bcc4044e0aa672e4e168049cd8b803d2cb0dd0f85b9a4cbe65603f63')
    hist=frozen('history.csv','233c01373a095bcf65313f059fce87bc03bd20c97bacabd41ad3defe6b4d03ad',['ticker'])
    book,refs=recover()
    out=dict(support=[],history=[],train=[])
    buffer=io.BytesIO()
    if release:
        out.update({k:[] for k in ('ledger','groups','effects','days','counts')})
    for tag,yr in cache621.ENDS.items():branch(tag,yr,book,refs,out,old,hist,release,buffer)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    result['gate']=pd.DataFrame(screen769.gates(result['support']))
    assert [len(result[k]) for k in ('support','history','train','gate')]==[54,918,108,6]
    if release:
        result['decision']=pd.DataFrame(decide(result))
    DIR.mkdir(exist_ok=True)
    for name,t in result.items():
        assert np.isfinite(t.select_dtypes('number')).all().all()
        path=DIR/(name+'.csv');buf=t.to_csv(index=False).encode()
        if check or release and name in ('support','history','train','gate'):assert path.read_bytes()==buf
        else:
            with path.open('xb') as f:f.write(buf)
        print(name,len(t),sha256(buf).hexdigest())
    return buffer.getvalue()


if __name__=='__main__':
    if '--stream' in sys.argv:
        assert {'--check','--release'}<=set(sys.argv)
        with os.fdopen(os.dup(1),'wb') as target:
            os.dup2(2,1)
            target.write(run(True,True))
    else:
        run('--check' in sys.argv,'--release' in sys.argv)
