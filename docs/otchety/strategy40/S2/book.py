"""Intraday long-only S2 execution. One order per stock/session."""
from dataclasses import dataclass
from decimal import Decimal as D, ROUND_HALF_UP

import numpy as np

from k12dev import M, cap, past


@dataclass(frozen=True)
class Scenario:
    bp: int = 2
    delay: int = 0
    fraction: int = 100
    capital: int = 10_000_000
    participation: int = 10
    upper: bool = False
    multiple: int = 1

    @property
    def reserve(self):
        return self.capital * 100 // M


SCENARIOS = dict(base=Scenario(), b7=Scenario(7), b12=Scenario(12), late=Scenario(delay=1),
                 half=Scenario(fraction=50), joint=Scenario(7, 1, 50),
                 m50=Scenario(capital=50_000_000), m100=Scenario(capital=100_000_000),
                 part25=Scenario(participation=25), high=Scenario(upper=True),
                 lot10=Scenario(multiple=10))


@dataclass
class Rule:
    reference: np.ndarray
    shock: np.ndarray
    scale: np.ndarray
    signal: np.ndarray
    accept: np.ndarray
    target: np.ndarray
    anchor: np.ndarray
    entry: int
    end: int = 28
    exit: str = 'target'
    budget: str = 'past'
    weight: object = 1.
    side: int = 1


def shock(reference, close):
    x = np.log(close / reference)
    s = past(x, 60, 120, mad=True)
    return x, s, (s > 0) & (x < -2 * s)


def exit_slot(p, i, j, rule, buy, cfg):
    o = p.open[i, j]
    goal = rule.target[i, j]
    if rule.exit=='offer':
        for t in range(buy+1+cfg.delay,rule.end):
            if p.high[i,j,t]>goal:
                return t,'offer',goal
        goal=np.inf
    if rule.exit == 'touch' and o[buy] < goal <= p.high[i, j, buy]:
        return buy, 'touch', goal
    pressure = 0
    when, reason = rule.end, 'time'
    if rule.exit=='rotate' and rule.anchor[i,j]:
        when=3
    if rule.exit=='defer' and not rule.anchor[i,j]:
        when=25
    if rule.exit=='reopen' and not rule.anchor[i,j]:
        when=8
    if rule.exit=='two_terms' and not rule.anchor[i,j]:
        when=9
    watch=rule.exit in ('wave','cross','stale','pressure','moving','reprice') or np.isfinite(goal)
    for k in range(buy + 1, rule.end - cfg.delay - 1 if watch else 0):
        close = p.close[i, j, k]
        target = goal
        if rule.exit in ('moving','reprice'):
            move = p.market[i,k,3]/p.market[i,rule.entry-1,3]
            if rule.exit == 'moving':
                target = goal*move
            elif np.isfinite(close) and close < goal and move <= np.exp(rule.shock[i,j]):
                when,reason = k+1+cfg.delay,'reprice'
                break
        if rule.exit=='cross' and p.market[i,k,3]<p.market[i,1,0]<=p.market[i,k-1,3]:
            when,reason=k+1+cfg.delay,'cross'
            break
        if rule.exit=='wave' and k>=buy+2:
            if p.market[i,k,3]<p.market[i,k-1,3]<p.market[i,3,3]:
                when,reason=k+1+cfg.delay,'wave'
                break
        if rule.exit=='stale' and k==buy+3:
            path=p.close[i,j,buy+1:k+1]*p.market[i,3,3]
            limit=p.market[i,buy+1:k+1,3]*rule.anchor[i,j]
            if (path<=limit).all():
                when,reason=k+1+cfg.delay,'stale'
                break
        if rule.exit=='confirm' and (k==buy+1 or not p.close[i,j,k-1]>=target):
            continue
        if close >= target:
            when, reason = k + 1 + cfg.delay, 'target'
            break
        pressure = pressure + 1 if close <= rule.anchor[i, j] else 0
        if rule.exit == 'pressure' and pressure >= 2:
            when, reason = k + 1 + cfg.delay, 'pressure'
            break
    for k in range(when, 53):
        if np.isfinite(o[k]):
            return k, reason, o[k]
    raise ValueError(('unclosed', p.days[i-p.first], j, buy, reason))


def price(x, bp):
    return D(str(x)) * (10000 + bp) / 10000


def cents(x):
    return int((x * 100).to_integral_value(rounding=ROUND_HALF_UP))


def charge(quantity, px):
    cost = quantity * px
    return cents(cost), cents(cost / 2000)


def allowance(reserve, turn, cfg, weight):
    if not np.isfinite(turn) or reserve <= 2:
        return D(0)
    available = D(reserve - 2) / D('100.05')
    amount = min(available, D(str(turn)) * cfg.participation / 100)
    return amount * D(str(weight)) * cfg.fraction / 100


FIELDS = [('day', 'i4'), ('j', 'i2'), ('buy', 'i2'), ('sell', 'i2'), ('status', 'U12'),
          ('limit', 'i8'), ('lot', 'i8'), ('q', 'i8'), ('o', 'f8'), ('x', 'f8'),
          ('debit', 'i8'), ('credit', 'i8'), ('fee', 'i8'), ('gross', 'i8'),
          ('net', 'i8'), ('over_in', '?'), ('over_out', '?'), ('bars', 'i2'), ('side', 'i2'),
          ('mark','f8'),('next_net','i8'),('next_bars','i2'),('route','U10'),
          ('partial','i8'),('pcash','i8'),('pfee','i8'),('saved','i8'),('early','i2')]


def execute(p, rule, cfg, ceiling=None, external=False):
    if external:
        assert ceiling is not None and (ceiling<=cfg.reserve).all()
    assert rule.side in (-1,0,1)
    slot = buy = rule.entry + cfg.delay
    assert 1 <= buy < rule.end <= 52
    med = cap(p, buy, cfg.upper)
    if rule.exit in ('scatter','hybrid'):
        med=np.where(rule.anchor==1,cap(p,buy+1,cfg.upper),med)
    if rule.budget=='common_two':
        med=np.minimum(cap(p,46+cfg.delay,cfg.upper),cap(p,47+cfg.delay,cfg.upper))
    elif rule.budget=='fixed':
        med=np.minimum(med,10000000/cfg.participation)
    elif rule.budget == 'pool':
        med=np.broadcast_to(np.min(np.where(rule.signal,med,np.inf),axis=1,keepdims=True),med.shape)
    elif rule.budget == 'groups':
        from rules69 import IDS
        med = np.broadcast_to(np.min(med[:,IDS],axis=1,keepdims=True),med.shape)
    elif rule.budget == 'unlimited':
        med = np.full_like(med, 1.e15)
    elif rule.budget=='auction':
        med=(p.high if cfg.upper else p.low)[:,:,0]*p.volume[:,:,0]
    elif rule.budget == 'current':
        med = (p.high if cfg.upper else p.low)[:, :, rule.entry-1] * p.volume[:, :, rule.entry-1]
    else:
        assert rule.budget == 'past'
    if rule.exit=='shares_cap':
        def typical(k):
            return past(np.where(p.present[:,:,53],p.volume[:,:,k],np.nan),20,40)
        size=np.minimum(typical(buy),typical(8))
    weight = np.broadcast_to(rule.weight, rule.signal.shape)
    assert ((weight >= 0) & (weight <= 1)).all()
    wallet = [cfg.reserve] * M
    days, js = np.nonzero(rule.signal[p.first:])
    ledger = np.zeros(len(days), dtype=FIELDS)
    ledger['day'], ledger['j'], ledger['buy'] = days, js, buy
    ledger['sell'] = -1
    for r, day, j in zip(ledger, days, js):
        i = day + p.first
        buy = slot+int(rule.exit in ('scatter','hybrid') and rule.anchor[i,j]==1)
        r['buy']=buy
        if not rule.accept[i, j]:
            r['status'] = 'filter'
            continue
        lot = int(p.lot[i, j]) * cfg.multiple
        r['lot'] = lot
        fund = min(cfg.reserve, wallet[j])
        if ceiling is not None:
            fund = min(fund, int(ceiling[day, j]))
        limit = allowance(fund, med[i, j], cfg, weight[i, j])
        r['limit'] = cents(limit)
        if not lot or not limit:
            r['status'] = 'no_budget'
            continue
        passive = False
        opening = p.open[i, j, buy]
        path = 'market' if np.isfinite(opening) else 'no_open'
        if rule.exit in ('night_limit','night_cancel','night_buy','kept','refill','once','rest','retry','withdraw','null_retry','phase','depleted','follows'):
            from limit_order import route
            buy,opening,passive,path = route(p,i,j,slot,rule,med[i,j])
        if rule.exit in ('shares','shares_cap') and np.isfinite(opening):
            if price(opening,0)>price(rule.reference[i,j],50):
                opening,path=np.nan,'protected'
        if rule.exit=='shares_once' and np.isfinite(opening):
            if p.low[i,j,buy]<rule.reference[i,j]:
                opening,path,passive=rule.reference[i,j],'limit1',True
            else:
                opening,path=np.nan,'expired'
        r['route'] = path
        r['buy'] = buy
        if not np.isfinite(opening):
            r['status'] = path
            continue
        short = rule.side == -1 or (rule.side == 0 and rule.shock[i,j] > 0)
        px = price(opening, 0 if passive else cfg.bp)
        q = int(limit // (lot * px)) * lot
        if rule.exit in ('shares','shares_cap'):
            worst=price(rule.reference[i,j],50)*(10000+cfg.bp)/10000
            q=int(limit//(lot*worst))*lot
            if rule.exit=='shares_cap':
                raw=size[i,j]
                q=min(q,int(raw*cfg.participation*cfg.fraction//(10000*lot))*lot) if np.isfinite(raw) else 0
        if short:
            safe = D(fund-3)/100 / (price(opening,-cfg.bp)*(D('1.0005')+D(1)/1825))
            q = min(q, int(safe//lot)*lot)
        if not q:
            r['status'] = 'sub_lot'
            continue
        overnight = rule.exit in ('hold','calm') and getattr(p,rule.exit)[i,j]
        stop=rule.exit in ('atband','atstock')
        if stop:
            wanted=getattr(p,rule.exit)[i,j]
            overnight=wanted==0
        if rule.exit=='hybrid':
            overnight=p.hold[i,j]
        if rule.exit in ('earlier','liquid','morning','offer_am','shares','shares_cap','shares_once','night_limit','night_cancel','night_buy'):
            overnight=True
        if overnight:
            due=6 if rule.exit=='earlier' else 8
            if rule.exit.startswith('night_'):
                due=1
            if rule.exit=='morning':
                request=int(rule.anchor[i,j])
                due=1 if request==0 else request+cfg.delay if request<8 else request
            if rule.exit=='liquid' and not p.liquid[i+1,j]:
                due=10
            sell=due+np.flatnonzero(p.present[i+1,j,due:53])[0]
            closing=p.open[i+1,j,sell]
            why='carry'
            if rule.exit=='offer_am':
                limit_px=rule.anchor[i,j]
                eligible=p.high[i+1,j,1+cfg.delay:8]>limit_px
                if eligible.any():
                    sell,closing,why=1+cfg.delay+eligible.argmax(),limit_px,'offer'
        elif stop:
            after=wanted+cfg.delay
            sell=after+np.flatnonzero(p.present[i,j,after:53])[0]
            closing=p.open[i,j,sell]
            why='recover'
        else:
            sell, why, closing = exit_slot(p, i, j, rule, buy, cfg)
        side = -1 if short else 1
        r['side'] = side
        debit, fee1 = charge(q, price(opening, 0 if passive else side*cfg.bp))
        credit, fee2 = charge(q, price(closing, 0 if why=='offer' else -side*cfg.bp))
        split=0
        middle=closing
        early=sell
        if rule.exit in ('scale_out','offset'):
            v=p.close[i,j,6]
            slots=np.flatnonzero(p.present[i,j,7+cfg.delay:19])
            if v>=np.sqrt(p.open[i,j,1]*p.close[i,j,2]) and len(slots) and q>=2*lot:
                early=7+cfg.delay+slots[0]
                middle=o_mid=p.open[i,j,early]
                qty=q//(2*lot)*lot
                if rule.exit=='offset' and p.close[i,j,5]<v<p.open[i,j,1]:
                    r['saved']=2*charge(qty,price(o_mid,0))[1]
                else:
                    split=qty
                    r['partial'],r['early']=qty,early
                    r['pcash'],r['pfee']=charge(qty,price(middle,-cfg.bp))
                    credit,fee2=charge(q-qty,price(closing,-cfg.bp))
                    credit+=int(r['pcash'])
                    fee2+=int(r['pfee'])
        if short:
            fee1 += cents(price(opening, -cfg.bp)*q/1825)
        assert debit + fee1 <= min(wallet[j], cfg.reserve)
        net = side*(credit - debit) - fee1 - fee2
        if not external:
            wallet[j] += net
        r['status'], r['sell'], r['q'], r['o'], r['x'] = why, sell, q, opening, closing
        r['net'], r['fee'], r['debit'], r['credit'] = net, fee1 + fee2, debit, credit
        r['gross'] = side*cents(D(q) * (D(str(closing)) - D(str(opening))))
        r['bars'] = p.present[i, j, buy:sell].sum()
        if split:
            r['gross']=cents(D(split)*(D(str(middle))-D(str(opening)))+
                             D(q-split)*(D(str(closing))-D(str(opening))))
        r['over_in'] = q * 100 > p.volume[i, j, buy] * cfg.participation
        r['over_out'] = (q-split) * 100 > p.volume[i+int(overnight), j, sell] * cfg.participation
        if split:
            r['over_out'] |= split*100 > p.volume[i,j,early]*cfg.participation
        if overnight:
            r['sell']=54+sell
            r['mark']=p.close[i,j,p.present[i,j]][-1]
            r['next_net']=credit-fee2-cents(D(str(r['mark']))*q)
            r['bars']=p.present[i,j,buy:].sum()
            r['next_bars']=p.present[i+1,j,:sell].sum()
    return ledger


def matrices(p, book, cfg):
    shape = len(p.days), M
    d, j = book['day'], book['j']
    arrays = {}
    for key in ('net', 'q', 'buy', 'sell', 'debit'):
        a = np.zeros(shape, dtype=np.int64)
        a[d, j] = book[key]
        arrays[key] = a
    arrays['opening'] = np.zeros(shape)
    arrays['opening'][d,j] = book['o']
    arrays['exp'] = np.zeros(shape)
    arrays['exp'][d, j] = (book['debit'] / cfg.reserve * book['bars']
                           / p.nbars[d + p.first, j])
    if 'partial' in book.dtype.names:
        arrays['partial']=np.zeros(shape,dtype=np.int64)
        arrays['partial'][d,j]=book['partial']
        for row in book[book['partial']>0]:
            i,h=row['day'],row['j']
            n=p.present[i+p.first,h,row['early']:row['sell']].sum()
            arrays['exp'][i,h]*=1-(row['partial']/row['q'])*n/row['bars']
    carry=book[book['sell']>=54]
    arrays['active']=arrays['q']>0
    if 'future_net' in book.dtype.names:
        arrays['net'][d,j]-=book['next_net']
        assert np.array_equal(book['future_net'].sum(1),book['next_net'])
        for h in range(1,11):
            use=book['sell']>=54*h
            a,b=d[use]+h,j[use]
            assert not arrays['active'][a,b].any()
            arrays['active'][a,b]=True
            arrays['net'][a,b]=book['future_net'][use,h-1]
            arrays['exp'][a,b]=(book['debit'][use]/cfg.reserve*book['future_bars'][use,h-1]
                                /p.nbars[p.first+a,b])
        if 'trim_q' in book.dtype.names:
            arrays['early_qty']=np.zeros(shape,dtype=np.int64)
            for row in book[book['trim_q']>0]:
                i,j=int(row['day']),int(row['j'])
                arrays['early_qty'][i,j]=row['trim_q']
                t=i+row['trim_sell']//54
                ratio=row['trim_q']/row['q']
                bars=p.nbars[t+p.first,j]
                if 'trim_open_day' in book.dtype.names and row['trim_open_day']:
                    assert t==i and 0<row['trim_bars']<=row['bars']
                    bars=row['bars']
                arrays['exp'][t,j]*=1-ratio*(1-row['trim_bars']/bars)
                arrays['exp'][t+1:i+1+row['sell']//54,j]*=1-ratio
        assert arrays['net'].sum()==book['net'].sum()
        return arrays
    if len(carry):
        d,j=carry['day'],carry['j']
        again=arrays['active'][d+1,j]
        if again.any():
            assert getattr(p,'reuse',False)
            assert np.all(arrays['buy'][d+1,j][again]>carry['sell'][again]-54)
        arrays['net'][d,j]-=carry['next_net']
        arrays['net'][d+1,j]+=carry['next_net']
        arrays['active'][d+1,j]=True
        arrays['exp'][d+1,j]+=carry['debit']/cfg.reserve*carry['next_bars']/p.nbars[d+p.first+1,j]
    return arrays
