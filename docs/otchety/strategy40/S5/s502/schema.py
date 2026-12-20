"""S5-02 v2. Data types and validation of the conditional ten-minute index clock."""
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
import math

import numpy as np
import pandas as pd

from candidate.projection import rational, coefficient
from conditional.schedule05 import Decision, address
from r05_adapter import PAPERS, START, TRADE, END, STEP, LIMIT, require

DAY = ('P', 'AQ', 'A', 'BK', 'BU', 'B', 'CK', 'CW', 'C')
NAMES = ('REF118', 'E_REF', *DAY, *('E_'+name for name in DAY))
PAIR = dict(A='AQ', B='BU', C='CW')
PRICE_ACTION = datetime(2015, 1, 20).date()


def index_closes(views, role):
    """Use only the authenticated intraday series. The model interval is [begin,begin+10m)."""
    require(role in ('author','independent'), 'index role')
    data = views[3]['index_bars']
    require(isinstance(data, pd.Series) and data.dtype == np.dtype(float) and len(data) > 0 and
            np.isfinite(data).all() and (data > 0.).all(), 'index values')
    t = data.index
    require(isinstance(t, pd.DatetimeIndex) and t.tz is None and not t.hasnans and
            t.is_unique and t.is_monotonic_increasing and t[0] >= START and t[-1] <= LIMIT-STEP
            and ((t[1:]-t[:-1]) >= STEP).all(), 'index model intervals')
    require(((t.weekday < 5) & (t.hour >= 10) & (t.hour < 19)).all(), 'index session')
    require(data.groupby(t.normalize()).last().equals(views[3]['index_days']), 'index derivation')
    result, skipped = {}, 0
    convert = rational if role=='author' else coefficient
    for stamp, value in data.items():
        if stamp.minute%10 or stamp.second or stamp.microsecond or stamp.nanosecond:
            skipped += 1
            continue
        slot = 1+6*(stamp.hour-10)+stamp.minute//10
        result.setdefault(stamp.date(),{})[slot] = convert('IMOEX',stamp,value)
    return result, skipped


def valid_inputs(bars, day, ix, lag):
    require(lag in (2,3) and TRADE.date()<=day<=END.date() and day.weekday()<5, 'day or lag')
    require(all(b.ticker in PAPERS and b.time.date()==day and 10<=b.time.hour<19 and
                b.time.minute%10==0 and not b.time.second and not b.time.microsecond
                and b.time.tzinfo is None and 0<b.low<=min(b.open,b.close)
                and max(b.open,b.close)<=b.high for b in bars), 'stock slot')
    require(len({(b.ticker,b.time) for b in bars})==len(bars), 'duplicate stock')
    for tape in ix:
        require(all(type(j) is int and 1<=j<=54 and isinstance(v,Fraction) and v>0
                    for j,v in tape.items()), 'index slot')


@dataclass(frozen=True)
class Snapshot:
    t: int
    depth: int = -1
    phase: int = -9
    missing_index: int = 0
    previous_n: int = 0
    previous_first: int = 0
    previous_last: int = 0
    previous_flat: bool = False
    automatic: bool = False
    can_fail: bool = False
    can_pass: bool = False
    upper_position: int = -1
    last_low: int = -1
    missing_votes: int = 0
    before: int = -1
    now: int = -1
    common: int = -1
    joined: int = -1
    left: int = -1
    width: int = -1


@dataclass(frozen=True)
class Result:
    facts: Snapshot
    decisions: dict


def issuance(day, result):
    return {name:address(day,d.k+1) if d.k else None for name,d in result.decisions.items()}


def label(state, t, lag, automatic=False):
    wanted = t+lag if state=='ELIGIBLE' else 0
    if wanted>12:
        state = 'SALE_DEADLINE'
    return Decision(state,t,t,wanted,0,automatic)


def votes(mask):
    return bin(mask).count('1')


def price_above(level, scale):
    """Least positive decimal quote reproduced by float64 strictly above a rational threshold."""
    try:
        v = float(level*scale)
    except OverflowError:
        return None
    if not math.isfinite(v):
        return None
    if Fraction(str(v))<=level*scale:
        v = math.nextafter(v,math.inf)
    if not math.isfinite(v):
        return None
    exact = Fraction(str(v))/scale
    require(exact>level and Fraction(str(math.nextafter(v,0.)))/scale<=level,'grid bracket')
    return exact
