"""S5-02 role one. Walk the joint close clock with a running stock prefix."""
from conditional.schedule05 import address, prior
from r05_adapter import PAPERS
from s502.schema import (DAY, Snapshot, Result, PRICE_ACTION, label, price_above,
                         valid_inputs, votes)


def bucket(z):
    if z==0:
        return 0
    return (1 if z>0 else -1)*(1+sum(abs(z)*10000>k for k in (25,50,100)))


def scan(bars,day,market,lag=2):
    ix,old = market.get(day,{}),market.get(prior(day),{})
    valid_inputs(bars,day,(ix,old),lag)
    base = dict(previous_n=len(old),previous_first=min(old,default=0),
                previous_last=max(old,default=0),
                previous_flat=bool(old) and max(old.values())==min(old.values()))
    tape = {(b.ticker,b.time):b for b in bars}
    out, maxima, prefix = {}, {}, {p:[] for p in PAPERS}
    indexes, holes = [], 0
    for t in range(1,11):
        now = address(day,t)
        if t in ix:
            indexes.append(ix[t])
        else:
            holes += 1
        for p in PAPERS:
            if p in out:
                continue
            bar = tape.get((p,now))
            if bar is None:
                out[p]=Result(Snapshot(0,**base),{k:label('MISSING_PREFIX',0,lag) for k in DAY})
                continue
            prefix[p].append(bar)
            if t<=3:
                maxima[p]=max(bar.high,maxima.get(p,0))
                continue
            high = maxima[p]
            if bar.close<=high:
                continue
            facts = dict(**base,t=t,depth=bucket(bar.close/high-1),missing_index=holes)
            order = {k:'MISSING_INDEX' for k in DAY}
            order['P']='ELIGIBLE'
            # The basket is an independent availability test, even when the index is missing.
            rows = [[tape.get((q,address(day,i))) for i in (1,t-1,t)] for q in PAPERS if p!=q]
            missing = sum(item is None for seq in rows for item in seq)
            facts['missing_votes']=missing
            if not missing:
                previous,current = [sum((1<<j) for j,seq in enumerate(rows)
                                        if seq[k].close<seq[0].close) for k in (1,2)]
                overlap = votes(previous&current)
                facts.update(before=previous,now=current,common=overlap,
                             joined=votes(current)-overlap,left=votes(previous)-overlap,
                             width=int(votes(current)>12) if votes(current)>=9 else -1)
            if not holes:
                phase = bucket(indexes[-1]/indexes[0]-1)
                relative = max(prefix[p][j].close/indexes[j] for j in range(3))
                threshold = relative*indexes[-1]
                scale = 100 if p=='IRAO' and day>=PRICE_ACTION else 1
                first = price_above(high,scale)
                facts.update(phase=phase,automatic=threshold<=high,
                             can_fail=first is not None and first<=threshold,
                             can_pass=price_above(max(high,threshold),scale) is not None)
                if prefix[p][-2].close<=relative*indexes[-2]:
                    order['AQ']='ELIGIBLE'
                    order['A']='ELIGIBLE' if bar.close>threshold else 'NO_RELATIVE'
                else:
                    order['AQ']=order['A']='ALREADY_ABOVE'
                if len(old)<2 or base['previous_flat']:
                    order['BK']=order['BU']=order['B']='NO_RANGE'
                else:
                    lower,upper = min(old.values()),max(old.values())
                    mid = (lower+upper)/2
                    facts['upper_position']=int(indexes[-1]>upper)
                    last = max((j for j,z in enumerate(indexes,1) if z<=mid),default=0)
                    facts['last_low']=last
                    order['BK']='ELIGIBLE'
                    if last>=t-1:
                        order['BU']=order['B']='NOT_UPPER'
                    else:
                        order['BU']='ELIGIBLE'
                        order['B']=('ALWAYS_HIGH' if last==0 else
                                    'ELIGIBLE' if indexes[last-1]>=lower else 'BELOW_RANGE')
                if missing:
                    order['CK']=order['CW']=order['C']='MISSING_BASKET'
                else:
                    order['CK']='ELIGIBLE'
                    if votes(current)<9:
                        order['CW']=order['C']='NOT_WEAK'
                    else:
                        order['CW']='ELIGIBLE'
                        order['C']='ELIGIBLE' if votes(previous)>=9 else 'NEW_WEAK'
            sample=Snapshot(**facts)
            out[p]=Result(sample,{k:label(order[k],t,lag,k=='A' and sample.automatic) for k in DAY})
    for p in PAPERS:
        if p not in out:
            out[p]=Result(Snapshot(0,**base),{k:label('NO_EVENT',0,lag) for k in DAY})
    return out
