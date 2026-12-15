"""Independent R11 frozen calculation. Only authorized §8 inputs, no primary outputs."""
import argparse
import hashlib
import json
from fractions import Fraction
from time import perf_counter
import numpy as np
import pandas as pd
from core import Interval,NeedPrecision,exact_equal,deletion,fold_keys,half_diagnostic
from numerics import qlike_bounds
from inputs import HERE,read_inputs,NAMES,digest


def pair(x):return [str(x.lo),str(x.hi)]
def integer_pair(x):
    assert x.lo.denominator==x.hi.denominator==1
    return [str(x.lo.numerator),str(x.hi.numerator)]
def ex(x):return dict(indices=list(x.indices),Q0P1=list(x.Q0P1),gap=None if x.gap is None else str(x.gap),cost=integer_pair(x.cost))
def smallcert(x,Q):
    return dict(lam=str(x['lam']),value=str(x['value']/Q),pi=[[j,str(v)] for j,v in x['pi']],costs=[str(v/Q) for v in x['costs']],delta=str(x['delta']/Q),delta_j=x['delta_j'])

def deletion_json(x):
    folds=[]
    for f in x['folds']:
        folds.append(dict(key=f['key'],F=list(f['F']),nT=f['nT'],empty=f['empty'],train=ex(f['train']),best=ex(f['best']),worst=ex(f['worst']),j=f['j'],parts=[integer_pair(v) for v in f['parts']],dt=integer_pair(f['dt'])))
    return dict(raw=[integer_pair(v) for v in x['raw']],folds=folds)


def cell(y,F,dates,targets):
    attempts=[]
    for work,bits in [(128,96),(256,192),(512,384),(1024,768)]:
        lo,hi=qlike_bounds(y[:,None],F,work=work,q=bits);cache={}
        def factory(rows):
            rows=np.asarray(rows,np.int64);key=tuple(map(int,rows))
            def equal(j,k):
                identity=(key,min(j,k),max(j,k))
                if identity not in cache:cache[identity]=exact_equal(y,F,rows,j,k)
                return cache[identity]
            return equal
        try:
            D=deletion(lo,hi,fold_keys(dates,targets,'D'),factory)
            M=deletion(lo,hi,fold_keys(dates,targets,'M'),factory)
            H=half_diagnostic(lo,hi,dates,factory)
            assert D['star'].indices==M['star'].indices
            Q=1<<bits
            if max(H['rho'].width,H['delta'].width)/Q>Fraction(1,10**12):raise NeedPrecision('Minimax width')
            rawhash=hashlib.sha256()
            for l,u in zip(lo,hi):rawhash.update((str((tuple(l),tuple(u)))+'\n').encode())
            h=dict(A=list(H['A']),B=list(H['B']),starA=ex(H['starA']),starB=ex(H['starB']),joint=list(H['joint']),cut=str(H['cut'].date()),gap=pair(H['gap'].scale(Fraction(1,Q))),raw_gap=pair(H['raw_gap'].scale(Fraction(1,Q))),rho=pair(H['rho'].scale(Fraction(1,Q))),delta=pair(H['delta'].scale(Fraction(1,Q))),lower=smallcert(H['lower'],Q),upper=smallcert(H['upper'],Q))
            return dict(bits=bits,work=work,digest=rawhash.hexdigest(),star=ex(D['star']),H=h,D=deletion_json(D),M=deletion_json(M),attempts=attempts),D,M,H
        except NeedPrecision as e:
            attempts.append(dict(work=work,bits=bits,reason=str(e)))
    raise NeedPrecision(f'Unresolved after permitted resource cap; no PASS: {attempts}')


def compute(authorized):
    assert authorized,'Separate root signal required'
    start=perf_counter();base,F,inventory,manifest,external=read_inputs(authorized=authorized)
    manifest.to_csv(HERE/'INPUTS.csv',index=False);base[['ticker','date','tp']].to_csv(HERE/'KEYS.csv',index=False)
    print('INPUTS §8 accepted',F.shape,'seconds',perf_counter()-start,flush=True)
    counts=base.groupby('ticker').size().to_dict();totals=dict(C_H=Interval(0,0))
    for kind in ['D','M']:
        for name in ['Dminus','D0','Dplus','P','R']:totals[f'R11{kind}_{name}']=Interval(0,0)
    totals['R11H_rho']=Interval(0,0);totals['R11H_delta']=Interval(0,0)
    cells=[];frame=base.assign(quarter=base.date.dt.quarter)
    for (ticker,quarter),idx in frame.groupby(['ticker','quarter'],sort=True).indices.items():
        idx=np.asarray(idx,np.int64);b=base.iloc[idx];y=b.rv.to_numpy(float);f=F[idx]
        result,D,M,H=cell(y,f,b.date,b.tp);Q=1<<result['bits'];ni=int(counts[ticker]);weight=Fraction(1,17*ni*Q)
        result.update(ticker=ticker,quarter=int(quarter),n=len(idx),n_i=ni,names=17,actions=1053,rows=[[str(t.date()),str(d.date())] for t,d in zip(b.date,b.tp)])
        totals['C_H']=totals['C_H']+D['star'].cost.scale(weight)
        for kind,x in [('D',D),('M',M)]:
            for name,value in zip(['Dminus','D0','Dplus','P','R'],x['raw']):totals[f'R11{kind}_{name}']=totals[f'R11{kind}_{name}']+value.scale(weight)
        hw=Fraction(len(idx),17*ni*Q)
        totals['R11H_rho']=totals['R11H_rho']+H['rho'].scale(hw);totals['R11H_delta']=totals['R11H_delta']+H['delta'].scale(hw)
        cells.append(result)
        print('FROZEN R11',ticker,quarter,'bits',result['bits'],'seconds',perf_counter()-start,flush=True)
    assert len(cells)==68;totals['C_H'].intersect(external)
    for kind in ['D','M']:
        C=totals['C_H'];dm,d0,dp,P,R=[totals[f'R11{kind}_{x}'] for x in ['Dminus','D0','Dplus','P','R']]
        (d0-C).intersect(P+R);assert C.lo<=dm.hi and dm.lo<=d0.hi and d0.lo<=dp.hi and P.hi>=0 and R.hi>=0
    assert totals['R11H_rho'].lo<=totals['R11H_delta'].hi and totals['R11H_delta'].lo<=2*totals['R11H_rho'].hi
    assert all(v.width<=Fraction(1,10**12) for v in totals.values())
    with (HERE/'INDEPENDENT.jsonl').open('w') as stream:
        for row in cells:stream.write(json.dumps(row,separators=(',',':'))+'\n')
    bounds=[]
    for name,value in totals.items():
        status=''
        if any(name==f'R11{k}_{d}' for k in ['D','M'] for d in ['Dminus','D0','Dplus']):status='above' if value.lo>Fraction(31,100) else 'within' if value.hi<=Fraction(31,100) else 'open'
        bounds.append(dict(measure=name,lower=str(value.lo),upper=str(value.hi),status=status))
    pd.DataFrame(bounds).to_csv(HERE/'BOUNDS.csv',index=False)
    result=dict(status='INDEPENDENT_FROZEN_PENDING_COMPARISON',cells=68,rows=4284,actions=1053,loss_cells=4284*1053,matrix_sha=digest(F),y_sha=digest(base.rv.to_numpy(float)),card_sha=hashlib.sha256((HERE.parents[1]/'reserve/R11.md').read_bytes()).hexdigest(),joint_in_every_H=all(bool(c['H']['joint']) for c in cells),seconds=perf_counter()-start,cell_sha=hashlib.sha256((HERE/'INDEPENDENT.jsonl').read_bytes()).hexdigest())
    (HERE/'FROZEN.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authorized',action='store_true');compute(p.parse_args().authorized)
