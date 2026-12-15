"""Audit output tables only, never import primary implementation."""
from checks import *
from synthetic import guard
import sys
FIELDS={
    'codes':KEY+['ticker'],
    'forecasts':KEY+['ticker','date'],
    'labels':KEY+['ticker','date'],
    'params':KEY+['ticker','quarter','j'],
    'ledger':KEY+['kind','rule','ticker'],
    'dates':KEY+['rule','tp']}
def compare(mine,theirs,keys,label):
    a=mine.copy()
    b=theirs.copy()
    for x in (a,b):
        for k in ('ticker','other'):
            if k in x:x[k]=x[k].fillna('')
        assert not x.duplicated(keys).any(),(label,x.columns)
        x.set_index(keys,inplace=True)
        x.sort_index(inplace=True)
    pd.testing.assert_index_equal(a.index,b.index,exact=False)
    problems=[]
    print(label,len(a),'extra',sorted(set(b.columns)-set(a.columns)),'own only',sorted(set(a.columns)-set(b.columns)))
    for k in a.columns.intersection(b.columns):
        y,z=a[k],b[k]
        both=y.isna()&z.isna()
        neq=~(y.eq(z)|both)
        if not neq.any():continue
        if k in ('alpha','U','K','J','K_minus_J','within','day','m17','gain','concentration','ratio') and label not in ('forecasts','codes'):
            err=(y-z).abs()
            ok=err.le(1e-12)&np.sign(y).eq(np.sign(z))
            print(label,k,'difference',neq.sum(),'max',err.max(),'over threshold/sign',sum(neq&~ok))
            neq&=~ok
        if neq.any():
            problems.append(k)
            print('DIFF',label,k,neq.sum(),pd.concat([y[neq],z[neq]],axis=1).head(3).to_string())
    return problems
def main(folder,refs,tables):
    guard()
    faults={}
    for label in tables:
        file='R12_EARLY_LEDGER' if label=='ledger' else label
        mine=read(HERE/('aligned_'+label+'.csv') if label in ('codes','ledger') else folder/(label+'.csv'))
        theirs=read(refs/(file+'.csv'))
        issues=compare(mine,theirs,FIELDS[label],label)
        if issues:faults[label]=issues
    assert not faults,faults
    print('MATCH',list(tables))
if __name__=="__main__":
    refs=Path(sys.argv[2]).resolve()
    assert refs.is_relative_to(HERE.parents[1]/'reserve/r12')
    main(HERE/sys.argv[1],refs,sys.argv[3:] or list(FIELDS))
