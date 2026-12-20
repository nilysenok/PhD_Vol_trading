"""Role-independent record formats. No price data or market entry points."""
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from conditional.schedule05 import Decision
from r05_adapter import PAPERS, TRADE, END, require

DAY = ('Q','AP','AR','A','BP','BR','B','CQ','CP','CR','C')
NAMES = ('REF118','E_REF',*DAY,*('E_'+k for k in DAY))
PAIRS = dict(A='LM', B='HL', C='DL')
SLOTS = (10,20,30,40)
AT = date(2015,1,20)


@dataclass(frozen=True)
class Snapshot:
    t: int = 0
    depth: int = 0
    zone: int = 0
    word: str = ''
    record: bool = False
    grid: str = 'NA'
    zero: int = 0


@dataclass(frozen=True)
class Result:
    facts: Snapshot
    decisions: dict
    windows: tuple


def valid(bars,day,lag):
    require(type(lag) is int and lag in (2,3) and TRADE.date()<=day<=END.date()
            and day.weekday()<5,'clock')
    for b in bars:
        t=b.time
        require(b.ticker in PAPERS and t.date()==day and 10<=t.hour<19 and t.minute%10==0
                and not (t.second or t.microsecond or getattr(t,'nanosecond',0)) and t.tzinfo is None,
                'clock address')
        require(all(isinstance(x,Fraction) for x in (b.open,b.high,b.low,b.close,b.volume))
                and 0<b.low<=min(b.open,b.close)<=max(b.open,b.close)<=b.high and b.volume>=0,
                'bar definition')
    require(len({(b.ticker,b.time) for b in bars})==len(bars),'duplicate address')


def verify(item,lag):
    f=item.facts
    require(len(item.windows)==4 and set(item.decisions)==set(DAY),'day inventory')
    require(f.t==next((t for t,w in zip(SLOTS,item.windows) if w=='Q'),0),'first Q')
    if not f.t:
        require(f==Snapshot() and set(item.decisions.values())=={Decision('NO_EVENT')},'no Q')
        return
    require(len(f.word)==5 and set(f.word)<=set('DLZMH') and f.depth in (1,2,3,4)
            and f.zone in (1,2) and 0<=f.zero<1024,'facts')
    yes={k for k,q in item.decisions.items() if q.status=='ELIGIBLE'}
    require('Q' in yes and ('CP' in yes)==('CQ' in yes and f.record),'control')
    for key in PAIRS:
        require(len(yes&{key,key+'R'})==int(key+'P' in yes),'non-partition')
    require(all(v.probe==v.k==f.t and v.target==(f.t+lag if k in yes else 0)
                for k,v in item.decisions.items()),'destination')
