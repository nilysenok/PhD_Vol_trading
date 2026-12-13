"""Independent draft formula oracles41; no production imports or execution."""
import math


def prices(values):
    out=[float(x) for x in values]
    if any(not math.isfinite(x) or x<=0 for x in out):
        raise ValueError('finite positive prices required')
    return out


def rsi(closes,window):
    c=prices(closes);out=[None]*len(c)
    if len(c)<=window:return out
    delta=[c[i]-c[i-1] for i in range(1,len(c))]
    gain=sum(max(x,0.) for x in delta[:window])/window
    loss=sum(max(-x,0.) for x in delta[:window])/window
    def value(g,l):return 100*g/(g+l) if g+l else 50.
    out[window]=value(gain,loss)
    for i in range(window+1,len(c)):
        gain=((window-1)*gain+max(delta[i-1],0.))/window
        loss=((window-1)*loss+max(-delta[i-1],0.))/window
        out[i]=value(gain,loss)
    return out


def acceleration(closes,window):
    c=prices(closes);out=[None]*len(c)
    for i in range(2*window,len(c)):
        new=c[i]/c[i-window]-1
        old=c[i-window]/c[i-2*window]-1
        out[i]=(new,old,new-old)
    return out


def mean_log_co(opens,closes,window):
    o,c=prices(opens),prices(closes)
    if len(o)!=len(c):raise ValueError('same daily rows required')
    values=[math.log(y/x) for x,y in zip(o,c)];out=[None]*len(c)
    for i in range(window-1,len(c)):
        out[i]=sum(values[i-window+1:i+1])/window
    return out


def phase_filter(base,multipliers,bar_days,day_dates,allowed):
    """Strictly earlier completed day; rejected phase cannot recover midphase."""
    out=[];accepted=False
    for i,on in enumerate(base):
        if on and (i==0 or not base[i-1]):
            past=[j for j,d in enumerate(day_dates) if d<bar_days[i]]
            accepted=bool(past and allowed[past[-1]])
        out.append(bool(on and accepted))
        if not on:accepted=False
    return out,list(multipliers)
