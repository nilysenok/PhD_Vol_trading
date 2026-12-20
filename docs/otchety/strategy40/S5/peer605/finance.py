"""Reconstruct returns and cash costs across calendars using only released aggregates."""
from collections import Counter,defaultdict
from decimal import Decimal as D
from itertools import combinations
from peer605.matching import PARTS,NAMES,PRIMARY,STOCKS,key
from peer605.sample import require

FIELDS='gn gi b dv u fee net rf xs'.split()


def amounts(r,close):
    close(sum(D(r[k]) for k in ('gn','gi','b','dv'))-D(r['fee']),r['net'],'gross')
    close(D(r['u'])/2000,r['fee'],'fee')
    close(D(r['net'])-D(r['rf']),r['xs'],'excess')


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
        for field in ('year','quarter'):
            by=defaultdict(dict)
            for r in t['ticker_'+field]:
                if r['p']==name:
                    require(NAMES[int(r['i'])]==name and r['t'] not in by[r[field]],'ticker identity')
                    by[r[field]][r['t']]=D(r['net'])
            require(len(by)==(7 if field=='year' else 28),'period count')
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


def compares(t,days,rank,check):
    close=check.close
    pairs={key(r):r for r in t['pairs']}
    require(len(pairs)==56 and PRIMARY<=pairs.keys(),'required comparisons')
    part_rank={}
    votes=Counter()
    for (a,b,p),r in pairs.items():
        comp=[q for q in t['composition'] if key(q)==(a,b,p)]
        require(len(comp)==5 and {v['group'] for v in comp}=={'carry','rank','common','only_a','only_b'},
                'composition groups')
        for metric in ('net','X','K'):
            x,y=D(r[metric+'_a']),D(r[metric+'_b'])
            close(x-y,r['delta_'+metric],'cash delta '+metric)
            if metric!='X':
                close(x-y,sum(D(c[metric]) for c in comp),'components '+metric)
            for name,val in ((a,x),(b,y)):
                if metric=='K':
                    close(val,part_rank.setdefault((name,p),val),'K in same part')
                else:
                    close(val,D(days[name,'part',p]['net' if metric=='net' else 'xs'])*100/17,'cash '+metric)
            if metric!='net':
                require(r['pass_'+metric]==('PASS' if x>y else 'REJECT'),'money sign '+metric)
                if (a,b,p) in PRIMARY:
                    votes[metric+'_'+r['pass_'+metric]]+=1
        if p=='R1':
            for pct in ('1','5','10'):
                z=[v for v in t['V'] if (NAMES[int(v['a'])],NAMES[int(v['b'])],v['p'])==(a,b,pct)]
                require(len(z)==5,'V groups')
                for side,name in zip('ab',(a,b)):
                    for field,target in [('net',days[name,'all','R']['net']),('k',rank[name,pct]['k'])]:
                        close(sum(D(v[field+'_'+side]) for v in z),target,'V '+field)
                    close(sum(int(v['out_'+side])+int(v['both']) for v in z),rank[name,pct]['removed'],'V count')
    require(sum(votes.values())==76,'money tests')
    return dict(votes)


def risk(t,days,check):
    close=check.close
    frames=defaultdict(dict)
    for r in t['P']:
        k=int(r['i']),int(r['j']),r['part']
        require(r['field'] not in frames[k] and 0<=int(r['loss'])<=int(r['n']),'risk group')
        frames[k][r['field']]=int(r['n'])
    require(len(frames)==459,'risk count')
    for i,j in combinations(range(18),2):
        for p in ('R','R1','R2'):
            count=frames[i,j,p]
            require(len(count)==9 and count['overlap']<=count['common']<=count['net'],'risk inclusion')
            require(len(set(v for k,v in count.items() if k not in ('overlap','common')))==1,'calendar risk')
    for q in t['drawdown']:
        close(D(q['sync'])+D(q['other']),q['dd'],'drawdown')
    for name in NAMES:
        matrix={r['ticker']:r for r in t['loss_pairs'] if r['p']==name}
        counts={int(r['n']):int(r['dates']) for r in t['loss_counts'] if r['p']==name}
        require(set(matrix)==set(STOCKS) and set(counts)==set(range(18)),'loss coverage')
        close(sum(counts.values()),days[name,'all','R']['dates'],'loss days')
        for p,q in combinations(STOCKS,2):
            close(matrix[p][q],matrix[q][p],'co-loss')
        close(sum(D(matrix[p][q]) for p,q in combinations(STOCKS,2)),
              sum(k*(k-1)//2*v for k,v in counts.items()),'co-loss pairs')
