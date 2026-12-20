"""Regular composition changes on the morning they are known. No current/future prices."""
from collections import Counter
import numpy as np
from flow7 import admit7,digest
from split_index7 import measure


def count_side(names):
    assert isinstance(names,tuple)
    clean=set()
    remove=0
    for name in names:
        key=name.strip().casefold()
        assert key and key not in clean and not any(c in key for c in ('|',';','\n','\t'))
        assert not ('мечел' in key and 'лср' in key)
        assert not any(c in key for c in ('mechel','lsr','mtlr','?'))
        clean.add(key)
        remove+=int('мечел' in key or 'лср' in key)
    return clean,len(clean)-remove


def notice(p,e,added,removed):
    assert 15<=(e-p).days<=28
    left,a=count_side(added)
    right,b=count_side(removed)
    assert not left.intersection(right)
    return p,e,len(left),len(right),a,b


def picture(known):
    stats=Counter()
    for p,e,l,r,a,b in known:
        stats.update(events=1,added=l,removed=r,changed=int(bool(l+r)),both=int(bool(l*r)),
                    external_added=a,external_removed=b,external_both=int(bool(a*b)),
                    originally_empty=int(not (l+r)),lost_all=int(l+r>0 and not (a+b)),
                    active_add=int(a>0 and b==0),active_remove=int(b>0 and a==0))
    return dict(stats)


def projection(view,dates,lag):
    assert lag in (0,1)
    # A, additions, removals, original size, age, days to start, month, day, first session of term,
    # publication ordinal, term ordinal. All dates in the local Moscow calendar.
    data=np.zeros((len(dates),11),int)
    known=[]
    for i,day in enumerate(dates):
        if i<lag or dates[i-lag]<admit7.clock.FIRST:
            continue
        data[i,6:8]=day.month,day.day
        asof=dates[i-lag]
        events=view(asof)
        assert len(events)>=len(known)
        for args in events[len(known):]:
            row=notice(*args)
            assert row[0]<asof and (not known or known[-1][1]<row[0])
            known.append(row)
        if not known:
            continue
        p,e,left,right,a,b=known[-1]
        assert p<asof<=day
        upcoming=day<e
        initial=i>0 and dates[i-1]<e<=day
        if upcoming or initial:
            data[i,:6]=upcoming,a,b,left+right,(day-p).days,(e-day).days
            data[i,8:]=initial,p.toordinal(),e.toordinal()
    stat=picture(known)
    stat.update(sessions=int(data[:,0].sum()),first_days=int(data[:,8].sum()))
    return data,stat


def before(n,folder,view,dates,d,base):
    normal,counts=projection(view,dates,0)
    assert tuple(counts[k] for k in ('events','added','removed','changed','both'))==(28,31,36,24,13)
    evidence=dict(coverage=counts,family='index')
    if n==324:
        late,stats=projection(view,dates,1)
        evidence.update(late=stats)
        path=folder/'index.npz'
        with path.open('xb') as f:
            np.savez_compressed(f,days=list(map(str,dates)),normal=normal,late=late)
        evidence.update(calendar=digest(path),screens=measure(folder,d,base,dates,normal,late))
    normal.setflags(write=False)
    return dict(evidence=evidence,features=dict(index_notice=normal))
