"""Price and volume attribution of 389B, using only two observed order ledgers."""
import json
import sys
import numpy as np
from series04.economics import payment,opening
from k12dev import TEMP,sha,write,attempt
from .runner import FOLDER


def attribute(out):
    records={r['id']:r['output'] for r in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
             if r['state']=='COMPLETE'}
    def checked(filename):
        file=TEMP/'r389a'/filename
        assert sha(file)==records['r389a'][filename]
        return file
    s=json.loads(checked('summary.json').read_text())['scenarios']
    days=np.load(checked('signals.npz'))['days']
    split=(days.astype('datetime64[Y]').astype(int)+1970<2019).sum()
    b,l=[np.load(checked(sc+'.npz'))['B'] for sc in ('base','late')]
    assert np.array_equal(b['day'],l['day']) and np.array_equal(b['j'],l['j'])
    assert np.array_equal(b['buy']+1,l['buy'])
    totals=opening(b,l)
    groups={}
    for x,y in zip(b,l):
        if not (x['q'] or y['q']):
            continue
        def status(t):
            return 'absent' if not t['q'] else 'reached' if t['trigger']>=0 else 'never'
        pair=status(x)+'_'+status(y)
        side='early' if x['day']<split else 'late'
        q=int(min(x['q'],y['q']))
        delta=int(y['net'])-int(x['net'])
        entry=sale=size=0
        if q:
            entry=payment(x,q,True)-payment(y,q,True)
            sale=payment(y,q,False)-payment(x,q,False)
            size=delta-entry-sale
        trigger=int(q>0 and x['trigger']==y['trigger'] and x['trigger']>=0)
        data=[1,entry,sale,size,delta if not q else 0,delta,trigger,int(x['net']),int(y['net'])]
        for label in ('all',pair,side+'_'+pair):
            groups.setdefault(label,np.zeros(len(data),np.int64))[:]+=data
    z=groups['all']
    for k,j in zip(('entry','sale','volume','unmatched','loss'),range(1,6)):
        assert z[j]==round(-100*totals[k])
    assert z[7]==round(100*s['base']['arms']['B']['net'])
    assert z[8]==round(100*s['late']['arms']['B']['net'])
    fields='count buy sell size unmatched change same_trigger base late'.split()
    output={k:dict(zip(fields,v/[1,100,100,100,100,100,1,100,100])) for k,v in groups.items()}
    write(out/'delta.json',output)
    for k,v in groups.items():
        if k.split('_')[0] not in ('early','late'):
            print(k,*np.round(v/[1,100,100,100,100,100,1,100,100],2))


if __name__=='__main__':
    with attempt(sys.argv[1],['delay389.py','../series04/economics.py','../audit.py','../book.py',
                              'REPORT389.md','VERIFY389.md','runner.py'],FOLDER) as output:
        attribute(output)
