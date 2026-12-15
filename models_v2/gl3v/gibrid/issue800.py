"""K803. Release only against the independently confirmed frozen support."""
from hashlib import sha256
import io
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from . import screen800 as pre,queue800 as r,pair591 as p,cache621
from .screen614 import evaluate
from .screen686 import pack

DIR=pre.DIR


def decision(a,ledger,groups):
    pairs=dict(W='H',U='D',S='R')
    for (tag,h),tab in a.groupby(['branch','h']):
        data=ledger[(ledger.branch==tag)&(ledger.h==h)]
        g=groups[(groups.branch==tag)&(groups.h==h)&(groups.axis=='ticker')]
        for k,ref in pairs.items():
            def win(z):
                return ((z[k+'_X']+1.e-12<z[['XP',ref+'_X']].min(axis=1))&
                        (z[k+'_C']+1.e-12<z[['B',ref+'_C']].min(axis=1))&
                        (z[k+'_B']+1.e-12<z.B))
            passed=tab.set_index('block').active.astype(bool)
            passed &= win(data.pivot(index='block',columns='rule',values='loss'))
            names=int(win(g.pivot(index='key',columns='rule',values='dq')).sum())
            for metric in ('rmse','mae'):
                w=data.pivot(index='block',columns='rule',values=metric)
                passed &= w[k+'_X']<=w.XP
            q=passed.index.str.contains('Q')
            victories=int(passed[q].sum())
            outer=int(passed[~q].item())
            yield dict(branch=tag,h=h,rule=k,wins=victories,outer=outer,names=names,
                       passed=int(victories*4>=3*q.sum() and outer and names>=9))


class Release:
    def start(self,out):
        for k in ('support','personal','residual','gate'):
            path=DIR/(k+'.csv')
            ref=subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(pre.ROOT.parents[2]))],
                                        cwd=pre.ROOT.parents[2])
            assert path.read_bytes()==ref
        gate=pd.read_csv(DIR/'gate.csv')
        assert len(gate)==6 and gate.passed.eq(1).all()
        self.buffer=io.BytesIO()
        out.update(params=[],ledger=[],groups=[],effects=[])

    def issue(self,states,z,ok,names,h,base):
        B,XP=base['B'],base['XP']
        actions=np.zeros((*B.shape,6))
        beta=np.zeros((17,6))
        for j,(coeffs,x,rho) in states.items():
            mask=ok[:,j]
            y,controls=r.features(z[mask,j],h)
            for k,(coef,sigma) in enumerate(coeffs):
                col=slice(2*k,2*k+2)
                u=y[:,col]-np.einsum('ni,ij->nj',controls[k],coef)
                y[:,col]=u/(4*sigma+abs(u))
            beta[j]=[r.solve(t,rho) for t in x.T]
            actions[mask,j]=y*beta[j]
        params=[]
        new={}
        shifts={}
        for i,k in enumerate(r.RULES):
            a=actions[:,:,i]
            g,c,f,v=r.transport(B,XP,a)
            for j,name in enumerate(names):
                params.append(dict(rule=k,ticker=name,beta=beta[j,i],limited=int((a[:,j]!=v[:,j]).sum())))
            for m,forecast,d in [('B',g,a/B),('C',c,v/B),('X',f,v/B)]:
                assert (forecast>0).all() and np.isfinite(forecast).all()
                new[k+'_'+m]=forecast
                shifts[k+'_'+m]=d
        return new,shifts,params

    def score(self,key,out,issued,names,s,y,v,frame,base,year):
        new,shifts,params=issued
        forecasts=dict(**base,**new)
        assert tuple(forecasts)==cache621.PARENTS+r.LABELS
        signatures={k:pack(self.buffer,x) for k,x in forecasts.items()}
        table=dict(ledger=[],groups=[])
        evaluate(names,s,year,y,forecasts,p.query(frame,s,names)['t'],signatures,table)
        for k,rows in table.items():
            out[k].extend(dict(**key,**a) for a in rows)
        out['params'].extend(dict(**key,**a) for a in params)
        loss={a['rule']:a['loss'] for a in table['ledger']}
        mask=y>0
        w=np.broadcast_to(1/(17*mask.sum(0)),mask.shape)[mask]
        for k,d in shifts.items():
            rule,m=k.split('_')
            parent='XP' if m=='X' else 'B'
            adj=np.log1p(base[parent][mask]*d[mask])
            log=(adj*w).sum()
            linear=(y[mask]*d[mask]*w).sum()
            gain=loss[parent]-loss[k]
            assert abs(log-linear-gain)<1.e-11
            bridge=0.
            if m=='X':
                bridge=(w*(adj-np.log1p(base['B'][mask]*d[mask]))).sum()
                assert abs(gain-loss['B']+loss[rule+'_C']-bridge)<1.e-11
            out['effects'].append(dict(**key,rule=k,log=log,linear=linear,bridge=bridge))

    def finish(self,result,check):
        assert len(result['ledger'])==1242 and len(result['params'])==5508 and len(result['effects'])==972
        result['decision']=pd.DataFrame(decision(result['support'],result['ledger'],result['groups']))
        assert len(result['decision'])==18
        data=self.buffer.getvalue()
        row=f'<f8 C {len(data)} {sha256(data).hexdigest()}\n'
        path=DIR/'storage.txt'
        if check:
            assert path.read_text()==row
        else:
            with path.open('x') as f:
                f.write(row)
        print(row.strip())


if __name__=='__main__':
    release=Release()
    if '--stream' in sys.argv:
        assert '--check' in sys.argv
        with os.fdopen(os.dup(1),'wb') as out:
            os.dup2(2,1)
            pre.run(True,release)
            out.write(release.buffer.getvalue())
    else:
        pre.run('--check' in sys.argv,release)
