"""Reconcile the historical input to 135A independently from actual portfolio income."""
from y2 import weight,prepare,run,main,previous,score,sys,np
import money


def reconcile(n,f,clean):
    models,notes = prepare(n,f,clean)
    x,w = weight(n,'A',clean,(1,1))
    trades,detail = money.ledger(clean,w,x)
    checks = []
    for j,start,end,value,edge in trades:
        if edge:
            continue
        j,start,end = int(j),int(start),int(end)
        times = np.where(np.isfinite(clean['o'][start:end+1,j]))[0]+start
        assert times[0]==start and times[-1]==end
        held = w[times[:-1],j]
        op = clean['o'][times,j]
        paid = clean['div'][times[1:],j]
        fee = .0005*np.abs(np.diff(np.r_[0.,held,0.])).sum()
        input_rate = ((np.log(op[1:]/op[:-1])+np.log1p(paid/op[1:]))*held).sum()-fee
        np.testing.assert_allclose(input_rate*100/3,value,rtol=0,atol=1.e-10)
        checks.append((j,start,end,value))
    assert len(checks)==detail['closed']
    notes['A'] = dict(signal_trades=np.array(checks),signal_weight=w)
    return models,notes


def calc(folder,emit,n):
    assert n==3
    return run(folder,emit,n,reconcile,previous,score,weight)


if __name__=='__main__':
    main(3,sys.argv[1],calc)
