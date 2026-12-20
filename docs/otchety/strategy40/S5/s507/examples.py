"""Static v1 witnesses. No market imports, ledger, disk or runner."""
from datetime import date,timedelta,datetime,time

WEEK=(
    (102,105,101,99,99,103,103,103),
    (105,101,99,99,99,103,103,103),
    (98,101,97,97,97,99,99,99),
    (98,101,99,97,97,103,103,103),
    (102,101,99,99,99,103,102,103),
    (102,101,99,99,99,103,103,102))
PIVOT=(
    (94,99,95.5,99.75,98,99.5,99.5),
    (95.5,99.75,94,99,98,99.5,99.5),
    (94,99,95.5,99.75,98,99.5,99),
    (94,99,95.5,99.75,99.5,99.5,99.5),
    (94,99,95.5,99.75,98,99,99),
    (96,100,96,100,98,99.5,99.5))
MONTH=((102,104,101,101,103),(104,102,101,101,103),(102,101,103,103,103),
       (102,101,103,103,102),(100,101,101,101,103))
OUTSIDE=((7,94,98,99.5,99.5),(7,94,99.5,100,100),(7,94,99.25,99.75,99.75),
         (7,94,98,100,100),(7,94,98,99.25,99.25),
         (8,95.5,98,99.5,99.5),(8,96,98,99.5,99.5))


def stamp(d,k):
    return datetime.combine(d,time(10))+timedelta(minutes=10*(k-1))


def schedule(y,m):
    start=date(y,m,1)
    previous=(start-timedelta(days=1)).replace(day=1)
    d=previous
    under=0
    while d.month in (previous.month,m):
        if d.weekday()<5 and (d.month==m or under<20):
            yield d
            under+=1
        d+=timedelta(days=1)


def dates(y,m):
    first=date(y,m,10)
    d=first+timedelta(days=(2-first.weekday())%7)
    return d,d+timedelta(days=14)


def assignment(y,m,number):
    a=(number-6*(y-2015))%17
    b=6*(a//6)
    return b+1+(a-b+m//2)%(5 if b==12 else 6)


def template(n,y=2015,m=1,extra=None):
    """Only non-default bars. 1-based addresses and template numbers."""
    custom={}
    def set_bar(d,k=20,high=97,low=97,close=97,op=97):
        custom[d,k]=op,max(high,close,op),min(low,close,op),close,1
    if n>=13:
        top,high,*cs=MONTH[n-13]
        set_bar(next(schedule(y,m)),high=top)
    for i,d in enumerate(dates(y,m)):
        def earlier(n):
            return d-timedelta(days=n)
        p=99
        if n<=6:
            high,h,*prices=WEEK[n-1]
            set_bar(earlier(9),high=high)
            set_bar(earlier(2),high=h)
        elif n<=12:
            low,z,bottom,p,*three=PIVOT[n-7]
            floor=96 if n==12 else 95.5
            if extra is not None:
                row,bottom,*three=OUTSIDE[extra]
                assert row==n
                if extra==6:
                    floor=96
            set_bar(earlier(9),low=low)
            set_bar(earlier(5),high=104,low=floor)
            set_bar(earlier(5),47,close=z)
            set_bar(earlier(2),high=101,low=bottom)
            prices=[*three,103,103,103]
        else:
            set_bar(earlier(9),high=101)
            set_bar(earlier(2),high=high)
            prices=[99,99,99,*cs]
            if n==14 and i:
                prices[-1]=103.5
        set_bar(earlier(1),high=100)
        set_bar(earlier(1),47,close=p)
        for k,c in enumerate(prices,1):
            o=prices[k-2] if k>1 else 97
            set_bar(d,k,max(o,c),min(o,c),c,o)
    return custom


def bars(n,y=2015,m=1,extra=None):
    edits=template(n,y,m,extra)
    for d in schedule(y,m):
        for k in range(1,48):
            yield (stamp(d,k),*edits.get((d,k),(97,97,97,97,1)))
