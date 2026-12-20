"""Independent S6-04 check limited to 29 aggregate tables from the approved revision."""
import csv
from decimal import Decimal as D
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

COMMIT = 'a4c2e088abba198b96f990cc90a6ec4377b4eabe'
PIN = 'dd2ff607975e9c1eaad08bf872c14c6d9282228b2a36f5afc15bf8c9e4ba86b7'
HERE = Path(__file__).resolve().parent
PARTS = ('R1','R2')


def blob(path, digest):
    raw = subprocess.check_output(['git','show',COMMIT+':docs/otchety/strategy40/S6/study04/'+path],cwd=HERE)
    if sha256(raw).hexdigest()!=digest:
        raise ValueError(path)
    return raw.decode()


def tables():
    a,b = map(json.loads,blob('summary01.jsonl',PIN).splitlines())
    assert a['calls']==b['calls']==0 and (a['event'],b['event'])==('START','SUCCESS')
    data = {}
    for key,pin in b['files'].items():
        assert key.replace('_','').isalnum()
        raw = blob('tables/'+key+'.csv',pin['sha'])
        data[key] = list(csv.DictReader(io.StringIO(raw)))
        assert len(data[key])==pin['rows']
    assert len(data)==29 and sum(map(len,data.values()))==37466
    return data


TICKERS = 'REF Q LO HA HI ZB HB BOX HC A B C E_Q E_HA E_HB E_HC E_A E_B E_C'.split()


def frontier(d):
    def dominates(a,b):
        return a!=b and all(x>=y for x,y in zip(a,b))
    return [k for k,v in d.items() if not any(dominates(w,v) for w in d.values())]


def total(t):
    maxdiff = D(0)
    count = 0

    def close(a,b):
        nonlocal maxdiff,count
        d = abs(D(a)-D(b))
        maxdiff = max(maxdiff,d)
        count += 1
        assert d<D('2e-12'),(a,b,d)

    scores = {q['p']:q for q in t['scores'] if q['view'] in ('primary','normalized_cut_fullraw')}
    ctrl = scores['CTRL']
    rank = {(TICKERS[int(q['i'])],q['p']):q for q in t['S']}
    days = {(q['p'],q['field'],q['key']):q for q in t['days']}
    assert len(days)==len(t['days']) and len(rank)==57
    goal,residual,flags = {},{},{}
    for i,name in enumerate(TICKERS):
        s = scores[name]
        r = days[name,'all','R']
        sh,annual,dd,pos = goal[name] = tuple(D(s[f]) for f in (
            'sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct'))
        residual[name] = (D(r['xs'])*100/17,D(rank[name,'5']['k'])*100/17,dd,pos)
        tests = (sh>=D('1.5'),all(D(s[str(y)])>0 for y in range(2015,2022)),D(s['mera'])<=D(ctrl['mera']),
                 dd>=D(ctrl['prosadka_pct']),D(s['without_best5'])>=1,sh>=D('2.06'),annual>=D('3.70'),
                 dd>=D('-4.7'),pos>=D('61.4'))
        flags[name] = ''.join(str(int(v)) for v in tests)
        assert D(s['vhodov'])==D(r['buy'])
        for key in ('t','year','quarter','month','part','regime','vol','liq','phase','losses'):
            z = [v for (k,a,b),v in days.items() if k==name and a==key]
            for f in ('net','fee','rf','xs','gn','gi','b','dv'):
                close(sum(D(q[f]) for q in z),r[f])
        for line in (j for j in t['C'] if int(j['i'])==i):
            y = line['period']
            z = r if y=='R' else days[name,'year',y]
            for f in ('net','rf','xs','fee','u'):
                close(z[f],line[f])
            close(D(z['u'])*D('0.0005'),z['fee'])
            close(z['net'],sum(D(z[f]) for f in ('gn','gi','b','dv'))-D(z['fee']))
            close(D(z['net'])-D(z['rf']),z['xs'])
            close(D(line['gross'])-D(line['fee']),line['net'])
        for top in ('1','5','10'):
            q = rank[name,top]
            close(D(q['top'])+D(q['k']),r['net'])
            assert int(q['n'])==int(D(r['buy']))
        for key in ('year','quarter'):
            for (p,f,v),q in days.items():
                if p!=name or f!=key:
                    continue
                z = [r for r in t['ticker_'+key] if r['p']==name and r[key]==v]
                assert len(z)==len({r['t'] for r in z})==17
                close(sum(D(r['net']) for r in z),q['net'])
        for part in PARTS:
            z = [q for q in t['state'] if (q['path'],q['part'])==(name,part)]
            d = days[name,'part',part]
            assert sum(int(x['filled']) for x in z)==D(d['buy'])
            for q in z:
                assert int(q['filled'])<=int(q['selected'])<=int(q['allowed'])<=int(q['n'])
        for field in ('part','t','year','sign'):
            z = [q for q in t['trades'] if q['p']==name and q['field']==field]
            for f in ('net','fee','xs'):
                close(sum(D(x[f]) for x in z),r[f])
            close(sum(D(x['k']) for x in z),rank[name,'5']['k'])
    rows = {(q['a'],q['b'],q['part']):q for q in t['pairs']}
    assert len(rows)==len(t['pairs'])==50
    section_k = {}
    votes = []
    for (a,b,p),q in rows.items():
        mixed = [r for r in t['composition'] if (r['a'],r['b'],r['part'])==(a,b,p)]
        assert len(mixed)==7
        for f in ('X','K','net'):
            x,y = D(q[f+'_a']),D(q[f+'_b'])
            close(x-y,q['delta_'+f])
            if f in ('K','net'):
                close(x-y,sum(D(e[f]) for e in mixed))
            for side,value in ((a,x),(b,y)):
                if f=='K':
                    close(section_k.setdefault((side,p),value),value)
                else:
                    close(value,D(days[side,'part',p]['xs' if f=='X' else 'net'])*100/17)
            if f!='net':
                assert q['pass_'+f]==('PASS' if x>y else 'REJECT')
                votes.append((a,b,p,f,x>y))
        if p=='R1':
            for pct in ('1','5','10'):
                z = [r for r in t['V'] if (TICKERS[int(r['a'])],TICKERS[int(r['b'])],r['p'])==(a,b,pct)]
                assert len(z)==5
                for side,name in zip('ab',(a,b)):
                    close(sum(D(x['net_'+side]) for x in z),days[name,'all','R']['net'])
                    close(sum(D(x['k_'+side]) for x in z),rank[name,pct]['k'])
                    assert sum(int(x['out_'+side])+int(x['both']) for x in z)==int(rank[name,pct]['removed'])
    for k in TICKERS:
        assert abs(section_k[k,'R1']+section_k[k,'R2']-D(rank[k,'5']['k'])*100/17)>D('1e-5')
    assert len(votes)==100 and sum(v[4] for v in votes)==80
    assert all(v[4]==(not (
        v[1] in ('REF','ZB') or v[0] in ('B','E_B') and v[1] in ('HB','E_HB') and v[2]=='R2')) for v in votes)
    print('positive',sum(q[4] for q in votes),frontier(goal),frontier(residual))
    for k in ('REF','Q','A','B','C','E_A','E_B','E_C'):
        r=days[k,'all','R']
        print(k,flags[k],*[round(D(r[f])*100/17,5) for f in ('net','fee','xs')],
              round(residual[k][1],5),*[round(y,4) for y in goal[k]])
    print('checked',count,maxdiff)


def coverage(t):
    target={}
    parts = ('R1','R2')
    def want(a,b,groups):
        for p in parts:
            for g in groups.split():
                k=a,b,p,g
                assert k not in target
                target[k]=None

    for a,b in zip('ABC',('LO','HI','BOX')):
        h='H'+a
        for x,y in [(h,b),(h,'Q'),(a,'Q'),('E_'+h,'E_Q'),('E_'+a,'E_Q')]:
            want(x,y,'both right bought_inside bought_right')
        want('E_'+a,'REF','right_day bought_day')
        want(a,b,'D_left D_right')
        for pre in ('','E_'):
            want(pre+a,pre+h,'common early')
            want(pre+a,'G','spare')
    want('HB','ZB','left right bought_left bought_right')
    want('W','Q','D_left D_right')
    assert len(target)==len(t['support'])==192
    for q in t['support']:
        k=tuple(q[f] for f in ('center','control','part','group'))
        assert target[k] is None
        n,d,s=target[k]=(int(q['keys']),int(q['dates']),int(q['tickers']))
        assert q['status']=='PASS' and max(d,s)<=n<=d*s and d>=20 and 5<=s<=17
    print('minima',*[min(q[i] for q in target.values()) for i in range(3)])
    for q in t['matched']:
        d=D(q['D'])
        assert ((d>0)-(d<0))==int(q['sign'])
        assert abs(D(q['m1'])-D(q['m2'])-d)<D('1e-10')
        for side in ('left','right'):
            n,b,s=(int(q[side+'_'+f]) for f in ('buys','dates','papers'))
            assert q[side+'_enough']==str(b>=20 and s>=5)
            if q['exclusion']=='all':
                c=q['center']
                control={'A':'LO','B':'HI','C':'BOX','W':'Q'}[c]
                assert (n,b,s)==target[c,control,q['part'],'D_'+side]
        if q['exclusion']=='all':
            gross=sum(D(q['diff_'+f]) for f in ('gn','gi','b','dv'))
            assert abs(gross-D(q['diff_fee'])-d)<D('1e-10')
            assert abs(d-D(q['diff_rf'])-D(q['diff_xs']))<D('1e-10')
            print(q['center'],q['part'],round(D(q['before_1'])-D(q['before_2']),4),round(d,4),q['weight'])
    return target


def timing(t,s):
    def one(name,**keys):
        row,=[q for q in t[name] if all(q[k]==v for k,v in keys.items())]
        return row

    def close(a,b):
        assert abs(D(a)-D(b))<D('2e-12'),(a,b)

    def amt(q):
        return D(q['hold'])+D(q['delay'])+D(q['dividends'])-D(q['commission'])

    direct={}
    for q in t['direct']:
        assert int(q['sign'])==(D(q['net'])>0)-(D(q['net'])<0)
        assert q['enough']==str(int(q['eligible_dates'])>=20 and int(q['eligible_papers'])>=5)
        if q['exclusion'] in ('all','prefix'):
            direct[q['p'],q['part'],q['test'],q['exclusion']]=q
    assert len(direct)==36
    scale=D(100)/17
    for a in ('A','B','C','E_A','E_B','E_C'):
        h=a[:-1]+'H'+a[-1]
        for p in PARTS:
            x,y=[one('time',path=k,part=p,session='DAY',own='filled') for k in (a,h)]
            assert x['n']==y['n'] and int(x['n'])==s[a,h,p,'common'][0]
            assert x['closed_same']==x['n'] and x['n']==x['filled']
            ea=one('acceleration',a=a,b=h,part=p,status='earlier')
            no=one('acceleration',a=a,b=h,part=p,status='no_signal')
            assert ea['observed']=='True' and no['observed']=='False'
            assert ea['n']==x['early']==ea['triggered'] and int(ea['n'])+int(no['n'])==int(x['n'])
            assert tuple(int(ea[k]) for k in ('n','dates','symbols'))==s[a,h,p,'early']
            for f in ('hold','delay','dividends','commission'):
                close(D(ea[f])+D(no[f]),x[f])
                close(D(ea[f+'_passive'])+D(no[f+'_passive']),y[f])
                close(no[f],no[f+'_passive'])
            close(x['commission'],D(x['n'])/1000)
            close(x['commission'],y['commission'])
            early=direct[a,p,'early','all']
            assert ea['n']==early['count']
            actual=amt(x)-amt(y)
            close(early['net'],actual)
            close(direct[a,p,'early','prefix']['net'],actual)
            close(one('pairs',a=a,b=h,part=p)['delta_net'],actual*scale)
            m=one('motion',p=a,part=p,field='spare',key='True')
            assert tuple(int(m[k]) for k in ('n','dates','symbols'))==s[a,'G',p,'spare']
            close(direct[a,p,'margin','all']['net'],m['net'])
            close(D(m['remaining'])-10*D(m['n']),m['after_fee'])
            clean=one('clean',p=a,part=p)
            assert D(clean['discarded'])==D(clean['forced'])==D(clean['carry'])==0
            night=0
            counts=[0,0]
            if a.startswith('E_'):
                reasons=[q for q in t['causes'] if (q['a'],q['b'],q['part'],q['session'])==(a,'REF',p,'NIGHT')]
                for q in reasons:
                    if q['group']=='only_b':
                        assert q['chain']=='start' and q['reason_a']=='sold' and q['sold_a']==q['n']
                        counts[0]+=int(q['n'])
                    elif q['group']=='only_a':
                        assert q['chain']=='consequence' and q['reason_b']=='occupied_or_closed_day'
                        counts[1]+=int(q['n'])
                    else:
                        close(q['net_a'],q['net_b'])
                    night+=D(q['net_a'])-D(q['net_b'])
                ref=one('time',path='REF',part=p,session='NIGHT',own='filled')
                ev=one('time',path=a,part=p,session='NIGHT',own='filled')
                assert int(ev['n'])==int(ref['n'])-counts[0]+counts[1]
                close(amt(ev)-amt(ref),night)
                close(one('pairs',a=a,b='REF',part=p)['delta_net'],(night+amt(x))*scale)
            close(clean['clean'],night+amt(x))
            print(a,p,x['n'],ea['n'],x['delayed'],m['n'],*counts,
                  *[round(v*scale,5) for v in (actual,D(m['net']),amt(x),night,night+amt(x))])


if __name__=='__main__':
    data=tables()
    total(data)
    timing(data,coverage(data))
