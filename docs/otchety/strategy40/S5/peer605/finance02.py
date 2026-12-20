"""Use the observed month and day calendar of the synthetic panel; validate every ticker."""
from collections import defaultdict
from decimal import Decimal as D
import re
from peer605.finance import FIELDS,amounts,PARTS,STOCKS,NAMES
from peer605.sample import require


def period(label,quarter):
    a=re.fullmatch(r'(201[5-9]|202[01])'+(r'Q([1-4])' if quarter else r'-(0[1-9]|1[012])'),label)
    require(a is not None,'period format '+label)
    y,n=map(int,a.groups())
    return y,n


def grid(t,close,expected):
    by=defaultdict(lambda:defaultdict(dict))
    for r in t['days']:
        if r['field'] not in ('period','quarter'):
            continue
        name=r['p']
        k=r['field']
        stamp=period(r['key'],k=='quarter')
        require(name in NAMES and stamp not in by[name][k],'repeated date bucket')
        by[name][k][stamp]=r
    panels=defaultdict(lambda:defaultdict(dict))
    for r in t['ticker_quarter']:
        p=r['p']
        label=period(r['quarter'],True)
        idx=panels[p][label]
        require(p in NAMES and NAMES[int(r['i'])]==p and r['t'] in STOCKS and r['t'] not in idx,
                'duplicate or invalid quarter ticker')
        idx[r['t']]=r['net']
    months=by['REF']['period'].keys()
    all_q=by['REF']['quarter'].keys()
    require(len(all_q)==expected and set(by)==set(panels)==set(NAMES),'matrix dimensions')
    for p in NAMES:
        monthly=by[p]['period']
        quarterly=by[p]['quarter']
        inferred=defaultdict(list)
        for (y,m),r in monthly.items():
            inferred[y,1+(m-1)//3].append(r)
        require(months==monthly.keys() and all_q==quarterly.keys()==inferred.keys()==panels[p].keys(),
                'quarter calendars '+p)
        for k,r in quarterly.items():
            require(set(panels[p][k])==set(STOCKS),'incomplete quarter')
            close(sum(map(D,panels[p][k].values())),r['net'],'quarter net')
            for field in [*FIELDS,'buy','sell','dates']:
                close(sum(D(v[field]) for v in inferred[k]),r[field],'quarter '+field)
    return dict(quarters=len(all_q),months=len(months),books=len(by),rows=len(t['ticker_quarter']))

def money(t,check):
    close=check.close
    days={(r['p'],r['field'],r['key']):r for r in t['days']}
    require(len(days)==len(t['days']),'day keys')
    rank={(NAMES[int(r['i'])],r['p']):r for r in t['S']}
    require(len(rank)==54,'three removals per path')
    costs={(NAMES[int(r['i'])],r['period']):r for r in t['C']}
    scores={r['p']:r for r in t['scores'] if r['view'] in ('primary','normalized_cut_fullraw')}
    require(set(scores)==set(NAMES)|{'CTRL'},'score identity')
    for name in NAMES:
        stock=days[name,'all','R']
        amounts(stock,close)
        close(stock['buy'],scores[name]['vhodov'],'score buys')
        for field in ('part','t','year','quarter','month','regime','liq','vol','losses','phase'):
            subset=[v for (k,g,_),v in days.items() if k==name and g==field]
            for f in FIELDS:
                close(sum(D(v[f]) for v in subset),stock[f],field+' '+f)
        for period in ['R',*map(str,range(2015,2022))]:
            c=costs[name,period]
            d=stock if period=='R' else days[name,'year',period]
            amounts(d,close)
            for k in ('net','fee','rf','xs','u'):
                close(d[k],c[k],'cash '+k)
            close(D(c['net'])+D(c['fee']),c['gross'],'cash gross')
            if D(c['u']):
                close((D(c['xs'])+D(c['fee']))/D(c['u']),c['limit'],'cost limit')
            else:
                require(not c['limit'],'empty turnover')
        for field in ('year',):
            by=defaultdict(dict)
            for r in t['ticker_'+field]:
                if r['p']==name:
                    require(NAMES[int(r['i'])]==name and r['t'] not in by[r[field]],'ticker identity')
                    by[r[field]][r['t']]=D(r['net'])
            require(set(by)==set(map(str,range(2015,2022))),'years')
            for label,totals in by.items():
                require(set(totals)==set(STOCKS),'ticker subset')
                close(sum(totals.values()),days[name,field,label]['net'],'ticker '+field)
        for cut in ('1','5','10'):
            z=rank[name,cut]
            close(D(z['top'])+D(z['k']),stock['net'],'K')
            close(z['n'],stock['buy'],'removal base')
        for field in ('t','part','year','sign'):
            trades=[q for q in t['trades'] if q['p']==name and q['field']==field]
            close(sum(int(r['n']) for r in trades),stock['buy'],'trades')
            for f in ('net','fee','xs'):
                close(sum(D(q[f]) for q in trades),stock[f],'campaign '+f)
            close(sum(D(r['k']) for r in trades),rank[name,'5']['k'],'K by trade')
        for part in PARTS:
            rows=[r for r in t['state'] if (r['path'],r['part'])==(name,part)]
            for r in rows:
                require(0<=int(r['filled'])<=int(r['selected'])<=int(r['allowed'])<=int(r['n']),
                        'order counts')
            for f in ('n','allowed','selected','filled','wait_n','paid_wait_n','late','same_open',
                      'changed','zero_v','unclosed','wait','paid_wait','gap','exit_gap'):
                value=sum(D(r[f]) for r in rows)
                for section in ('time','execution'):
                    others=[r for r in t[section] if r['path']==name and r['part']==part]
                    close(value,sum(D(r[f]) for r in others),'orders '+section+' '+f)
                if f=='filled':
                    close(value,days[name,'part',part]['buy'],'confirmed buys')
                    close(value,sum(int(v['n']) for v in t['duration'] if
                                    v['path']==name and v['part']==part),'durations')
    return days,rank
