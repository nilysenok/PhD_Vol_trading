"""S2-338: attribute the differences against S2-332, using just signed historical settlements."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys

import numpy as np

from audit_cuts217 import stress
from audit_exits200 import SCENARIOS
from audit_marks179 import payment, reconstruct
from audit_reversal import HERE, registry, require, signed, trace
from audit_waiting298 import halves


def identity(a,b,fields,mask=slice(None)):
    for field in fields:
        require(np.array_equal(a[field][mask],b[field][mask]),'different '+field)


def old_paths(old,new):
    require(set(old)==set('TACU') and set(new)==set('TACUB'),'common reservation only')
    first=new['T']
    filled=first['q']>0
    tagged=first['nday']>=0
    require(not (tagged&~filled).any(),'signal without purchase')
    for b in list(old.values())+list(new.values()):
        identity(first,b,['day','j'])
        require(np.array_equal(b['q']>0,filled),'different fills')
        identity(first,b,['buy','o','nday'],filled)
    for data in (old,new):
        for b in data.values():
            identity(data['T'],b,['q','debit'])
    for k in 'TU':
        identity(old[k],new[k],['sell','x'],filled)
    for k,source in zip('ABC','TAC'):
        identity(new[k],old[source],['sell','x'],filled&tagged)
        identity(new[k],old['U'],['sell','x'],filled&~tagged)
    return filled,tagged


def sale(row,qty,bp):
    value,charge=payment(row['x'],int(qty),-bp)
    return value-charge


def contribution(new,old,pick,bp,late):
    """Same entry in both exit rules. Compare the proceeds on the smaller purchase."""
    q=np.minimum(new['T']['q'],old['T']['q'])[pick]
    a,u=new['T'][pick],new['U'][pick]
    change=np.array([sale(y,n,bp)-sale(x,n,bp) for n,x,y in zip(q,a,u)],dtype=np.int64)
    def split(array):
        return halves(array,late[pick])
    result=dict(buys=halves(pick,late),common=split(change),
                differences=split(new['T']['q'][pick]!=old['T']['q'][pick]))
    for k,book in [('old',old),('new',new)]:
        raw=(book['U']['net']-book['T']['net'])[pick]
        result[k]=split(raw)
        result[k+'_size']=split(raw-change)
    return result


def compare(old,new,bp,days):
    filled,tag=old_paths(old,new)
    late=days[new['T']['day']]>=np.datetime64('2019-01-01')
    free=filled&~tag
    effect=contribution(new,old,free,bp,late)
    grouped={}
    for key,source in zip('ABC','TAC'):
        b=new[key]
        former=old[source]
        old_gain=former['net']-old['T']['net']
        gain=b['net']-new['T']['net']
        require(np.all(old_gain[~tag]==0),'old path')
        require(np.all(gain[free]==(new['U']['net']-new['T']['net'])[free]),'no signal')
        changed=tag & (b['sell']!=new['T']['sell'])
        grouped[key]=dict(changed=halves(changed,late),prior=halves(old_gain,late),
                          new=halves(gain*tag,late),size=halves(gain*tag-old_gain,late),
                          total=halves(gain,late))
        row=grouped[key]
        require(np.array_equal(np.add(row['prior'],row['size'])+effect['new'],row['total']),
                'composition')
    return dict(no_signal=effect,tagged=grouped)


def audit(log):
    sources,summary={},{}
    days=None
    for n,row,journal,folder in registry(338):
        if n not in (332,338):
            continue
        root,pins=trace(row,journal,folder)
        sources[n]=(root,pins)
        log('SOURCE',number=n,run=root.name,pins=pins,report=row['report_sha256'])
        with np.load(BytesIO(signed(root/'signals.npz',pins['signals.npz'])),allow_pickle=False) as signals:
            other=signals['days'].astype('datetime64[D]')
        require(len(other)==1709 and np.all(other[1:]>other[:-1]) and
                str(other[0])=='2015-03-27' and str(other[-1])=='2021-12-30' and
                (days is None or np.array_equal(days,other)),'calendar')
        days=other
        summary[n]=json.loads(signed(root/'summary.json',pins['summary.json']))['scenarios']
        require(set(summary[n])==set(SCENARIOS),'scenarios')
    count=0
    for mode in SCENARIOS:
        bp=12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        file=mode+'.npz'
        rows,pnl={},{}
        for n,(root,pins) in sources.items():
            keys='TACU' if n==332 else 'TABCUX'
            with np.load(BytesIO(signed(root/file,pins[file])),allow_pickle=False) as data:
                rows[n]={k:data[k] for k in keys}
            for k,book in rows[n].items():
                cash,_,_=reconstruct(book,bp,days)
                require(cash.sum()==round(summary[n][mode]['arms'][k]['net']*100),'total settled')
                count+=1
                if n==338:
                    pnl[k]=cash
        # X owns a separate four-night reservation calendar. Compare its dated cash only.
        result=compare(rows[332],{k:v for k,v in rows[338].items() if k!='X'},bp,days)
        comparisons={k:stress(pnl['B']-pnl[k],days) for k in 'TAUX'}
        log('MATCH',mode=mode,versus=comparisons,**result)
    log('PASS',scenarios=len(SCENARIOS),books=count)


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'bridge338_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            item=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',question='338 reuse of earlier sales, volume and concentration',code={
            p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_bridge338.py','audit_cuts217.py','audit_cuts189.py','audit_waiting298.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            audit(emit)
        except BaseException as e:
            emit('ERROR',error=str(e)[:200])
            raise
