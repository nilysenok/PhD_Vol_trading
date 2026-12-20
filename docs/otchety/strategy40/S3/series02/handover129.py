"""Use the stored executions to compute commissions on literal role handovers."""
import numpy as np
import json
from s3audit import HERE,BASE,a


def switches(held,k,k_support,right,valid):
    switched = np.zeros_like(held,bool)
    role = np.zeros(held.shape[1],bool)
    for t,row in enumerate(held):
        if not t:
            continue
        i = t-1-(t%9!=0)
        role &= row
        # A continuing position with k off may still be awaiting an exit.
        to_fast = ~k[i] & k_support[i] & ~role
        back = k[i] & role
        switched[t] = (to_fast|back)&right[t]&row&held[t-1]&valid[t]
        role ^= switched[t]
    return switched


def main():
    from matrix import observations
    p = BASE/'129'/'01'
    rows = (HERE/'log129.jsonl').read_text()
    a.require((p/'journal.jsonl').read_text()==rows,'journal')
    records = list(map(json.loads,rows.splitlines()))
    a.require(records[-1]['event']=='COMPLETE','complete')
    pins = {v['name']:v['output'] for v in records if v['event']=='PAIR_AGREES'}
    books = {}
    for key in ('A','K1','B','H','C','J'):
        path = p/(key+'.npz')
        a.require(a.digest(path)==pins[key],key)
        books[key] = np.load(path)
    dates = a.read_dates()
    val = observations(dates)
    k = books['K1']['state']
    h = books['A']['main_held']
    rights = books['A']['rights']
    diff = switches(h,k,books['A']['state'],rights,val)
    assert not books['H']['main_removed'].any()
    assert not (diff & (books['A']['main_fills']!=0)).any()
    for part in ('h1','h2'):
        ix = a.rubrics(dates)[part]
        mask = np.repeat(ix,9)
        count = diff[-len(mask):][mask].sum()
        drop = books['B']['main_removed'][-len(mask):][mask].sum()
        print(part,'switch',count,'fee pp',count*.1/3,'withdrawn',drop)
        for tag in ('A','B','H','C','J'):
            z = books[tag]
            weight = z['main_weight']
            flow = np.diff(weight,axis=0,prepend=0.)
            add = (flow>0)&(z['main_fills']==0)
            print(tag,'buys',np.sum((z['main_fills'][-len(mask):][mask])>0),
                  'topups',add[-len(mask):][mask].sum(),'fee',round(100*z['fee'][ix].sum(),5),
                  'gross',round(100*z['gross'][ix].sum(),5))


if __name__=='__main__':
    main()
