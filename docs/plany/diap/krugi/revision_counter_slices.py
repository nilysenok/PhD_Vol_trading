"""Only in-memory summaries of checked B publications, in original log units.

Rank identities here cross tables B; exact T.net ordering and A.w5 are
the responsibility of the two upstream implementations with access to A.
"""
import math
import pandas as pd

KEYS = dict(U='i t entry',S='i p',V='a b p kind',W='a b side state',C='i period',O='i t entry')
PAIRS = [(2,0),(3,1),(4,0),(5,1),(6,0),(7,1),(8,0),(9,0),(10,1),(11,1),(8,9),(10,11)]
PCTS = (1,5,10)
PERIOD = ['R']+list(map(str,range(2015,2022)))
TOL = 2.e-12


def require(ok,where):
    if not ok:
        raise ValueError('B slices: '+where)


def equal(x,y,where):
    require(abs(x-y)<=TOL,where)


def value(v):
    x = float(v)
    require(math.isfinite(x),'nonfinite observation')
    return x


def count(v):
    x = value(v)
    require(x>=0 and x.is_integer(),'nonintegral count')
    return int(x)


def extract(r,ints,reals,nullable=''):
    q = {k:count(r[k]) for k in ints.split()}
    q.update({k:value(r[k]) for k in reals.split()})
    q.update({k:None if pd.isna(r[k]) else value(r[k]) for k in nullable.split()})
    return q


def distribution(xs):
    n = len(xs)
    total = math.fsum(xs)
    return dict(n=n,total=total,mean=total/n if n else None)


def oracle(rows):
    closed = [r for r in rows if not pd.isna(r['last'])]
    losses = [r for r in closed if r['last']<0]
    recovered = sum(r['best']>0 for r in losses)
    return dict(n=len(closed),negative=len(losses),best_positive_when_negative=recovered,
                share=recovered/len(losses) if losses else None,
                gain=math.fsum(r['gain'] for r in closed),last=math.fsum(r['last'] for r in closed),
                best=math.fsum(r['best'] for r in closed),
                shift=distribution([r['shift'] for r in closed]))


def diagnostics(O):
    periods = {'R':O,'R1':[r for r in O if r['entry']<'2019'],'R2':[r for r in O if r['entry']>='2019']}
    result = {}
    for period,rows in periods.items():
        finished = [r for r in rows if not pd.isna(r['last'])]
        pending = [r for r in rows if pd.isna(r['last'])]
        states = dict(negative=[r for r in finished if r['last']<0],
                      zero=[r for r in finished if r['last']==0],
                      positive=[r for r in finished if r['last']>0])
        result[period] = dict(closed=oracle(finished),
            signs={k:oracle(v) for k,v in states.items()},
            open=len(pending),shift_all=distribution([r['shift'] for r in rows]),
            shift_open=distribution([r['shift'] for r in pending]))
    return result


def by_rank(U,O):
    book = {(r['t'],r['entry']):r for r in O}
    require({(r['t'],r['entry']) for r in U}==set(book),'U/O keys')
    closed,sequence = [],[]
    for j,r in enumerate(sorted(U,key=lambda x:x['rank']),1):
        need = book[r['t'],r['entry']]
        value(need['shift'])
        require('2015-01-01'<=r['entry'][:10]<='2021-12-30' and count(r['rank'])==j,'rank or date')
        flags = [pd.isna(need[k]) for k in ['n','at','best','last','gain']]
        require(all(flags) or not any(flags),'partial exit')
        if all(flags):
            sequence.append(None)
            continue
        require(count(need['n'])>0 and r['entry']<need['at']<'2021-12-31','exit time')
        last,best,gain = (value(need[k]) for k in ('last','best','gain'))
        require(gain>=0 and best>=last,'negative gain')
        equal(best-last,gain,'exit arithmetic')
        if closed:
            require(last<=closed[-1]+2*TOL,'inverted rank')
        closed.append(last)
        sequence.append(last)
    return sequence


def costs(C):
    require({str(r['period']) for r in C}==set(PERIOD),'cost periods')
    output = {}
    for row in C:
        v = extract(row,'u','net gross rf fee xs','limit')
        output[str(row['period'])] = v
        equal(v['net']+v['fee'],v['gross'],'gross')
        equal(v['net']-v['rf'],v['xs'],'excess')
        equal(.0005*v['u'],v['fee'],'fee')
        require((v['u']==0)==(v['limit'] is None),'commission denominator')
        if v['u']:
            equal((v['limit']-.0005)*v['u'],v['xs'],'limit')
    for k in ('net','gross','rf','u','fee','xs'):
        equal(math.fsum(output[p][k] for p in PERIOD[1:]),output['R'][k],'year totals')
    return output


def removed(U,O,S,C):
    ranked = by_rank(U,O)
    missing = ranked.count(None)
    n = len(ranked)
    require(2*n-missing==C['R']['u'],'turnover')
    require({r['p'] for r in S}==set(PCTS),'S percent inventory')
    result = {}
    for r in S:
        p = count(r['p'])
        m = min(n,max(1,round(n*{1:.01,5:.05,10:.10}[p]))) if n else 0
        v = extract(r,'n removed open open_removed','top k positive','share')
        result[str(p)] = v
        require(all(count(x['top'+str(p)])==int(x['rank']<=m) for x in U),'selection')
        require([v[k] for k in ('n','removed','open','open_removed')]==
                [n,m,missing,ranked[:m].count(None)],'selection counts')
        equal(v['top']+v['k'],C['R']['net'],'total money')
        require(v['positive']>=0 and (v['positive']==0)==(v['share'] is None),'positive mass')
        if v['positive']:
            equal(v['top']/v['positive'],v['share'],'share')
        # A closed result is bound to the B.last opening within TOL per trade.
        for members,field in [(ranked[:m],'top'),(ranked[m:],'k')]:
            if None not in members:
                require(abs(math.fsum(members)-v[field])<=TOL*max(1,len(members)),'closed membership')
        if not missing:
            require(abs(math.fsum(x for x in ranked if x>0)-v['positive'])<=TOL*max(1,n),'positive check')
        nonpositive = sum(x is not None and x<=0 for x in ranked[:m])
        v['nonpositive_closed'] = nonpositive
    for p in ('5','10'):
        equal(result[p]['positive'],result['1']['positive'],'positive invariant')
    return result


def decomposition(a,b,V,S):
    kinds = ['same','exit','only_a','only_b']+(
        ['entry_'+x+'_'+y for x in ('day','night') for y in ('day','night')]
        if (a,b)==(10,11) else ['entry'])
    require({(r['p'],r['kind']) for r in V}=={(p,k) for p in PCTS for k in kinds},'V cells')
    out = {str(p):{} for p in PCTS}
    for r in V:
        g = extract(r,'n out_a out_b both','net_a net_b k_a k_b')
        key = r['kind']
        out[str(r['p'])][key] = g
        require(g['out_a']+g['out_b']+g['both']<=g['n'],'excess removal')
        for side in ('a','b'):
            if not g['n'] or key=='only_'+('b' if side=='a' else 'a'):
                require(g['net_'+side]==g['k_'+side]==g['out_'+side]==g['both']==0,'absent side')
    for p,groups in out.items():
        for k,r in groups.items():
            for field in ('n','net_a','net_b'):
                equal(r[field],out['1'][k][field],'V membership invariant')
        for side,i in [('a',a),('b',b)]:
            s = S[str(i)]['S'][p]
            absent = 'only_'+('b' if side=='a' else 'a')
            require(sum(r['n'] for k,r in groups.items() if k!=absent)==s['n'],'V count')
            require(sum(r['out_'+side]+r['both'] for r in groups.values())==s['removed'],'V removed')
            equal(math.fsum(r['net_'+side] for r in groups.values()),s['top']+s['k'],'V net')
            equal(math.fsum(r['k_'+side] for r in groups.values()),s['k'],'V k')
    return out


def blocked(W,groups):
    require({(r['side'],r['state']) for r in W}==
            {(s,k) for s in ('a','b') for k in ('blocked','none','other')},'W inventory')
    result = {}
    for s in ('a','b'):
        part = {r['state']:extract(r,'n','net k5') for r in W if r['side']==s}
        total = groups['5']['only_'+s]
        for r in part.values():
            if not r['n']:
                require(r['net']==r['k5']==0,'W empty')
        require(sum(g['n'] for g in part.values())==total['n'],'W count')
        for col,field in [('net','net_'),('k5','k_')]:
            equal(math.fsum(r[col] for r in part.values()),total[field+s],'W '+col)
        result[s] = part
    return result


def reduce(tables):
    """JSON-ready detached summaries. An unavailable comparison never becomes zero."""
    require(set(tables)==set(KEYS),'inventory')
    for k,key in KEYS.items():
        d = tables[k]
        require(not d.duplicated(key.split()).any() and not d[key.split()].isna().any().any(),'keys '+k)
        if 'i' in key.split():
            require(set(d.i)<=set(range(12)),'foreign ID')
    output = {}
    for i in range(12):
        u,s,c,o = (tables[k].loc[tables[k].i==i].to_dict('records') for k in 'USCO')
        by_period = costs(c)
        output[str(i)] = dict(C=by_period,S=removed(u,o,s,by_period),O=diagnostics(o),V={},W={})
    v,w = tables['V'],tables['W']
    require(set(zip(v.a,v.b))<=set(PAIRS) and set(zip(w.a,w.b))==set(PAIRS[:2]),'pairs')
    flags = v.attrs.get('pairs')
    if flags is not None:
        require(set(flags)=={f'{a}/{b}' for a,b in PAIRS},'availability inventory')
    for a,b in PAIRS:
        rows = v.loc[(v.a==a)&(v.b==b)].to_dict('records')
        book = output[str(a)]
        status = 'available' if rows else 'unavailable'
        if flags is not None:
            require(flags[f'{a}/{b}']==status,'V availability')
        if not rows:
            require(a>=4 and b<2,'missing required comparison')
            book['V'][str(b)] = dict(status=status,groups=None)
            continue
        groups = decomposition(a,b,rows,output)
        book['V'][str(b)] = dict(status=status,groups=groups)
        if a in (2,3):
            book['W'][str(b)] = blocked(w.loc[(w.a==a)&(w.b==b)].to_dict('records'),groups)
    return output
