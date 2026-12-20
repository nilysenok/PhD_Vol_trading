"""Common-support strata on the closed prefix of a synthetic or approved projected day."""
from fractions import Fraction
from bisect import bisect_left

from conditional.schedule05 import prior, address
from conditional.independent05 import start
from r05_adapter import PAPERS, require

PAIRS = dict(A='AD', B='BP', C='CQ')


def band(x):
    require(x>0,'nonpositive depth')
    return bisect_left((25,50,100),x*10000)+1


def layers(tape,d,p,t,test):
    """Author: use 16 direct normalized prices with the target excluded."""
    require((test in PAIRS or test=='CM') and 4<=t<=10,'test')
    old = prior(d)
    current = lambda paper,i:tape[paper][address(d,i)]
    def past(paper,i):
        return tape[paper][address(old,i)]
    quote = current(p,t).close
    gap,market,spread = 0,0,0
    if test=='B':
        bars = [past(p,i) for i in range(1,55)]
        base = (max(b.high for b in bars)+min(b.low for b in bars)+bars[-1].close)/3
        jump = current(p,1).open-bars[-1].close
        gap = (jump>0)-(jump<0)
    else:
        base = max(current(p,i).high for i in range(1,4))
    if test in ('C','CM'):
        require(t>4 or test=='CM','structural')
        series = [sum(current(q,i).close/past(q,54).close for q in PAPERS if q!=p)/16
                  for i in range(1,t+1)]
        distance = series[-1]/max(series[:3])-1
        market = 0 if test=='CM' and distance<=0 else band(distance)
        spread = 0 if max(series)==min(series) else band((max(series)-min(series))/series[0])
    return band(quote/base-1),gap,market,spread


def peer_layers(tape,d,p,t,test):
    """Second construction: integer comparisons of ratios after a sum over peer series."""
    from datetime import timedelta
    def classify(delta,base):
        if delta<=0 or base<=0:
            raise ValueError('zero or negative distance')
        return 1+sum(delta*10000>base*threshold for threshold in (25,50,100))
    before = d-timedelta(days=3 if d.weekday()==0 else 1)
    local = [tape[p][start(d,i)] for i in range(1,t+1)]
    gap = dist = amplitude = 0
    if test=='B':
        previous = [tape[p][start(before,i)] for i in range(54,0,-1)]
        ceiling = max(b.high for b in previous)+min(b.low for b in previous)+previous[0].close
        gap = 1 if local[0].open>previous[0].close else -int(local[0].open<previous[0].close)
        depth = classify(local[t-1].close*3-ceiling,ceiling)
    else:
        ceiling = max(x.high for x in local[:3])
        depth = classify(local[t-1].close-ceiling,ceiling)
        if test in ('C','CM'):
            if t==4 and test=='C':
                raise ValueError('impossible precedence')
            sums = [Fraction()] * t
            for other in reversed(PAPERS):
                if other==p:
                    continue
                close = tape[other][start(before,54)].close
                for j in range(len(sums)):
                    sums[j] += tape[other][start(d,j+1)].close/close
            base = max(sums[:3])
            dist = 0 if test=='CM' and sums[-1]<=base else classify(sums[-1]-base,base)
            amplitude = 0 if min(sums)==max(sums) else classify(max(sums)-min(sums),sums[0])
    return depth,gap,dist,amplitude
