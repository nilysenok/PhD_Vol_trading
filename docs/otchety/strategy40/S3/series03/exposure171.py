"""Upper bounds from signed service arrays alone. No strategy or market replay."""
from read3 import load,flow3,table,np


def touched(raw,known,x,key,label):
    prefix = label+'_'
    held,fills,checks,rights = (x[prefix+name] for name in ('held','fills','reasons','rights'))
    assert np.array_equal(fills.cumsum(0),held)
    assert np.all(raw+1.e-12>=known) and np.all(known>=0)
    unknown = (raw-known>1.e-12)&np.roll(held,1,axis=0)
    assert not unknown[0].any()
    events = set()
    seen,active = 0,0
    for i,j in zip(*np.where(checks)):
        stop = i*9
        hits = np.where(unknown[:stop,j])[0]
        if not len(hits):
            continue
        seen += 1
        if key in 'AD':
            start = np.flatnonzero(~rights[:stop,j])[-1]+1
        elif key in 'CF':
            start = np.where(fills[:stop,j]>0)[0][-1]
        else:
            start = 0
        recent = hits[hits>=start]
        if len(recent):
            active += 1
            events.update((int(k),int(j)) for k in recent)
    return [int(np.count_nonzero(checks)),int(unknown.sum()),seen,active,len(events)]


def report():
    ref = load(130,flow3.S2,['main_paid','main_known'])['A']
    raw,known = ref['main_paid'],ref['main_known']
    assert np.count_nonzero(raw)==171 and np.count_nonzero(known)==145
    assert (raw-known>1.e-12).sum()==26
    labels = ['main','entry','exit','both']
    x = load(171,fields=[s+'_'+k for s in labels for k in ('held','fills','reasons','rights')])
    rows = []
    for key in 'ABCDEF':
        for label in labels if key in 'ABC' else labels[:1]:
            rows.append([key,label,*touched(raw,known,x[key],key,label)])
    print(table(['171','Срок','Проверок','Переносов без подтверждения','Позднее проверок',
                 'В границах памяти','Разных переносов в памяти'],rows))


if __name__=='__main__':
    report()
