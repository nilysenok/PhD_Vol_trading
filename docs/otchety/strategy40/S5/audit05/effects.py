"""Reconcile changes across each signed path using aggregate tables alone."""
from collections import Counter, defaultdict
from decimal import Decimal as D
from fractions import Fraction
from itertools import combinations
import json

from aggregate import group, conditional, cash_rows

PART=('R1','R2')
KINDS=('FIRST','AGAIN','NIGHT')
DAY='N M MA OA A MB OB B L CP CH C'.split()
PRE=('','E_')
CONTROLS={'A':'N MA OA M','B':'N MB OB M','C':'N M L CP CH'}
MAIN=[(p+a,p+b) for p in PRE for a,items in CONTROLS.items() for b in items.split()]
MAIN += [('E_'+k,'E_REF') for k in 'ABC']
WIDE=[(p+k,p+'N') for p in PRE for k in 'M MA MB OA OB L CP CH'.split()]
OTHER=[('E_'+k,'E_REF') for k in DAY if k not in ('A','B','C')]
OTHER += [('E_'+k,k) for k in DAY]+[(p+a,p+b) for p in PRE for a,b in combinations('ABC',2)]
PAIRS=MAIN+WIDE+OTHER
assert (len(MAIN),len(WIDE),len(OTHER),len(set(PAIRS)))==(29,16,27,72)


def index(rows,keys):
    keys=keys.split()
    out=defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def total(rows,k):
    return sum((q[k] for q in rows),D(0))


class Compare:
    def __init__(self):
        self.err=D(0)
        self.n=0

    def __call__(self,a,b):
        err=abs(D(a)-D(b))
        assert err<=D('2e-12'),(str(a),str(b))
        self.n+=1
        self.err=max(err,self.err)


def amounts(row):
    """Signed fractions for all three arithmetics. None means empty common support."""
    conditional(row)
    if row['weight']==0:
        return None
    ans=[]
    for r in json.loads(row['contrasts']):
        triple=tuple(Fraction(int(a),int(b)) for a,b in r['ratios'])
        assert [(v>0)-(v<0) for v in triple]==r['signs']
        ans.append(triple)
    if len(ans)==4:
        for i in range(3):
            assert ans[3][i]==ans[0][i]+ans[1][i]-ans[2][i]
    return ans


def history(row,j):
    values=amounts(row)
    if values is None:
        return 'absent'
    a,b,c=values[j]
    if row['status']!='SUPPORTED':
        return 'short'
    if len({(v>0)-(v<0) for v in (a,b,c)})>1:
        return 'unstable'
    return 'positive' if a>0 else 'negative' if a<0 else 'zero'


def stress(t):
    effects=group(t['support'],'book part')
    omitted=index(t['exclusions'],'book part')
    assert set(effects)==set(omitted) and len(effects)==88
    assert len(group(t['exclusions'],'book part excluded'))==1804
    stats={}
    for key,q in effects.items():
        cuts=omitted[key]
        assert len(cuts)==(21 if key[1]=='R1' else 20)
        for r in cuts:
            assert r['sides']==q['sides'] and r['required']==q['required']
            for field in ('weight','common','cells'):
                assert r[field]<=q[field]
            for i in range(q['sides']):
                for tag in ('matched','raw'):
                    for suffix in ('n','dates','tickers'):
                        field=f'{tag}{i}_{suffix}'
                        assert r[field]<=q[field]
        for j in range(4 if q['sides']==4 else 1):
            values=amounts(q)
            keys=(*key,j)
            stat=dict(value=None if values is None else values[j],state=history(q,j))
            for typ in ('year','paper'):
                subset=[z for z in cuts if z['excluded'].isdigit()==(typ=='year')]
                assert len(subset)==(17 if typ=='paper' else len(cuts)-17)
                stat[typ]=dict(Counter(history(z,j) for z in subset))
                supported=[(amounts(z)[j][0],z['excluded']) for z in subset if z['status']=='SUPPORTED']
                stat[typ+'_range']=(min(supported),max(supported)) if supported else None
            stats[keys]=stat
    assert len(stats)==112
    return stats


def chronology(t,same):
    orders=index(t['delay'],'book part')
    reserve=index(t['reserve'],'book part')
    fills=index(t['components'],'book part')
    clocks=group(t['clock'],'book part')
    assert len(clocks)==52 and len(group(t['reserve'],'book part kind state outcome'))==len(t['reserve'])
    for (book,p),clock in clocks.items():
        if book=='REF118':
            continue
        x,y,z=orders[book,p],reserve[book,p],fills[book,p]
        cash_rows(x,y,z)
        ledger=index(x,'kind state reason')
        cash=group(y,'kind state outcome')
        assert set(ledger)==set(cash)
        for k,r in cash.items():
            for field in ('n','accepted'):
                assert total(ledger[k],field)==r[field]
            assert sum(q['n'] for q in ledger[k] if q['sale']!='NOT_FILLED')==r['wanted']
            assert 0<=r['different']<=r['accepted'] and r['strict']<=r['accepted']
            assert 0<=r['own_denial']+r['wanted_lost']<=r['reserve_denied']
        ids='kind state t sale'
        executed=index([q for q in x if q['sale']!='NOT_FILLED'],ids)
        accounts=group(z,ids)
        assert set(accounts)==set(executed)
        for key,v in accounts.items():
            assert v['n']==total(executed[key],'n')
            same(v['k'],v['net']-v['removed'])
            same(v['gross'],v['net']+v['fee'])
            closed=key[-1]!='RIGHT_EDGE'
            same(v['fee'],D(v['n'])*(1+closed)/2001/17)
        assert total(y,'wanted')==clock['n']
        same(total(z,'k'),clock['k'])
        same(total(z,'net'),clock['entry_net'])
        if book=='E_REF':
            continue
        pairs=index(x,'kind')
        first=pairs['FIRST',]
        again=pairs['AGAIN',]
        assert total(first,'n')==total(again,'n')
        for s,reason in [('X','CANCEL'),('Y','CLOSED')]:
            assert sum(q['n'] for q in first if q['reason']==reason)==sum(q['n'] for q in again if q['state']==s)
        assert all(q['initial_logsum']==q['logsum'] for q in again)
    for (book,p,s),q in group(t['funnel'],'book part state').items():
        rows=[r for r in orders[book,p] if r['kind']=='AGAIN' and r['state']==s]
        assert total(rows,'n')==q['n'] and total(rows,'daylight')==q['filled']
        assert total(rows,'accepted')==q['accepted']
        assert q['n']==q['accepted']+q['rejected']
        for field,obstacle in zip(('incomplete','unavailable','occupied','ban'),
                                  ('INCOMPLETE','NO_STATE','OCCUPIED','BAN')):
            assert q[field]==sum(z['n'] for z in rows if obstacle in z['obstacles'])
    for a in t['shapes']:
        if a['state']=='Y':
            assert a['first_d']!=1
        if a['grid_w']:
            assert a['prior']=='STRICT' and a['old'] and a['local']
    return fills


def reconcile(t):
    same=Compare()
    fills=chronology(t,same)
    diffs=group(t['differences'],'a b part')
    assert set(diffs)=={(a,b,p) for a,b in PAIRS for p in (*PART,'R')}
    sections=group(t['slices'],'book group label')
    tail=group(t['tail'],'book top')
    rows=index(t['moves'],'a b part')
    ledger=group(t['clock'],'book part')
    summaries={}
    for a,b in PAIRS:
        for p in (*PART,'R'):
            periods=PART if p=='R' else (p,)
            d=diffs[a,b,p]
            w=[z for part in periods for z in rows[a,b,part]]
            x,y=[sections[k,'total' if p=='R' else 'part',p] for k in (a,b)]
            same(d['gross'],sum(x[k]-y[k] for k in ('gn','gi','b','dv')))
            same(d['net'],d['gross']-d['fee'])
            same(d['xs'],d['net']-d['rf'])
            for k in ('net','fee','rf','xs','gi','dv','gn','u','forced','open_day'):
                same(d[k],x[k]-y[k])
            z=dict(body=x['b']-y['b'])
            for kind in KINDS:
                sel=[v for v in w if v['kind']==kind]
                z[kind]=total(sel,'net')
                for k,field,absent in ((a,'plus','LOST'),(b,'minus','ADDED')):
                    q=[r for part in periods for r in fills[k,part] if r['kind']==kind]
                    assert total(q,'n')==sum(i['n'] for i in sel if i['state']!=absent)
                    same(total(q,'net'),total(sel,field))
            for state in ('COMMON','ADDED','LOST','MOVED'):
                q=[v for v in w if v['state']==state]
                z[state]=total(q,'net')
                z[state+'_n']=int(total(q,'n'))
            assert not z['MOVED_n']
            same(sum(z[k] for k in KINDS),d['entry_net'])
            same(d['entry_net']-d['transfer'],d['net'])
            for pct in ('1','5','10'):
                unique=total(w,'out_unique_'+pct)
                common=total(w,'out_common_'+pct)
                z['unique'+pct],z['common'+pct]=unique,common
                if p=='R':
                    for c,field in ((a,'out_a_'),(b,'out_b_')):
                        assert total(w,field+pct)==tail[c,int(pct)]['n']
                    same(unique+common,tail[a,int(pct)]['removed']-tail[b,int(pct)]['removed'])
                if pct=='5':
                    same(d['k'],d['entry_net']-unique-common)
                    for name,field in ((a,'out_a_5'),(b,'out_b_5')):
                        assert sum(ledger[name,j]['removed'] for j in periods)==total(w,field)
            summaries[a,b,p]=z
    for pre in PRE:
        for p in (*PART,'R'):
            for focus,rest in (('A','MA'),('B','MB'),('C','M')):
                for field in ('gross','net','xs','k','clean','fee','reduced'):
                    def delta(a,b):
                        return diffs[pre+a,pre+b,p][field]
                    same(delta(focus,'N'),delta(focus,rest)+delta(rest,'N'))
    return summaries,same
