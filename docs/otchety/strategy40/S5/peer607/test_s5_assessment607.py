"""One integrated invented inventory. Artificial rows have no economic meaning."""
from itertools import product,combinations
import pytest
from peer607 import assessment607 as v
from peer607 import test_s5_grid_peer607 as grid
from peer607 import test_s5_ticker_years607 as years
from peer607 import test_s5_charges607 as charges
from peer607 import test_s5_decisions607 as timing
from peer607 import test_s5_groups_fixture607 as match

l=v.l


def gross(data):
    path=v.effects
    books={(k,p):dict(dict.fromkeys(path.METRICS,'0'),h5='0',buys='0') for k,p in product(l.PATHS,path.PART)}
    rows={(a,b,p,k):dict(added='1',lost='-1',common='-2',delta='0')
          for a,b in l.REQUIRED+l.ADDED for p,k in product(path.PART,path.METRICS)}
    bridge=dict.fromkeys([k+'_'+tag for k in ('gross','net','xs','fee','rf')
                           for tag in ('entry','financial','carry')],'0')
    bridge.update(status='conditional',fixed_X='0')
    threshold=dict.fromkeys(('buys','sides','carried','night','paid','funding','balance'),'0')
    threshold.update(breakeven='',target='',gap='',unit='')
    data.update(ranked=books,effects=rows,
        entry_bridge={('E_'+k,p):bridge for k,p in product(l.DAY,path.PART)},
        threshold={k:threshold for k in product(l.DAY+l.PATHS[13:],path.PART)},
        C={(str(i),y):dict(net='0',gross='0',xs='0',u='0',rf='0',fee='0',limit='')
                         for i,y in product(range(25),('R',*l.YEARS))})


def calendar(data):
    d,a,q=years.sample()
    for rows in (d,a,q):
        for (k,field,key),r in rows.items():
            n=len(l.YEARS) if field=='all' else len(l.ACTIVE[key]) if field=='part' else 1
            r.update(dict.fromkeys(years.y.SLOTS,'0'),buy='0',sell='0',dates=str(n))
    k={(str(i),str(j),p) for i,j in combinations(range(25),2) for p in v.charges.PART}
    data.update(days=d,ticker_year=a,ticker_quarter=q,joint=dict.fromkeys(k),O=dict.fromkeys(k),
                P=dict.fromkeys([(*x,i) for x in k for i in range(9)]))
    data.update(timing.examples())
    levels={}
    for path in l.PATHS[1:]:
        for part,n in v.decisions.BASE.items():
            for i,k in enumerate(v.decisions.stages(path)):
                item={}
                for name,w in zip(v.decisions.AXES,(n,n//17,17)):
                    item[name]=str(0 if i else w)
                    item['base_'+name]=str(int(not i))
                    item['share_'+name]=item['base_'+name] if i<=1 else ''
                levels[path,part,k]=item
    data['funnel']=levels


def sample():
    data,names=match.case()
    data.update(charges.empty())
    gross(data)
    calendar(data)
    data['pairs']={(r['a'],r['b'],r['part']):r for r in grid.rows()[0]}
    data['composition']={(*k,g):dict(net='0',K='0') for k in data['pairs']
                       for g in ('only_a','only_b','rank','common','carry')}
    data['masks']=dict(enumerate(grid.mock(None)))
    data['omissions']={(*k,tag,x):dict(active=str(tag=='P' or x in l.ACTIVE[k[2]]),effect='0',
                                          original='0',remainder='0')
                       for k in v.annual.KEYS for tag,items in [('Y',l.YEARS),('P',names)] for x in items}
    for key in l.support():
        data['support'][key]=dict(dates='1',tickers='1',keys='1',status='INSUFFICIENT')
    counts=v.Counter(q[0][-1] for q in l.support())
    data['tests']={(center,k):dict(passed='False',stage='INSUFFICIENT',unstable='0',
                      missing=str(counts[center])) for k,center in l.conditions().items()}
    ctrl=dict(mera='0',prosadka_pct='0')
    data['scores']={('CTRL',name):ctrl for name in ('normalized_cut_fullraw','b','c','d')}
    data['scores'].update({(p,'primary'):dict(sharpe_ew='0') for p in l.PATHS})
    for key in l.ALL-set(data):
        data[key]=dict.fromkeys(range(l.EXPECTED.get(key,0)))
    return data


def test_full():
    data=sample()
    result=v.assess(data)
    assert result['annual']['masks']==14400
    assert {q['decision'] for q in result['outcome'].values()}=={'INSUFFICIENT'}
    assert result['calendar']['dates']==7 and result['clock']['decisions']==37*31042


@pytest.mark.parametrize('bad',[dict(stage='REJECT'),dict(passed='True'),dict(passed=''),dict(missing='0'),dict(unstable='1')])
def test_bad_flags(bad):
    data=sample()
    matched=v.paired607.evaluate(data,set('ABCDEFGHIJKLMNOPQ'))
    next(iter(data['tests'].values())).update(bad)
    with pytest.raises(AssertionError):
        v.verdict(data,matched)


def test_primary():
    scores=sample()['scores']
    r=scores['E_A','primary']
    r.update(dict.fromkeys(l.YEARS,'0.5'),sharpe_ew='1.5',mera='0',prosadka_pct='0',without_best5='1')
    assert v.primary(scores,'A')
    for key,bad in [('mera','0.001'),('mera',''),('prosadka_pct','-0.01'),('without_best5','.999'),('2015','0')]:
        assert not v.primary({**scores,('E_A','primary'):dict(r,**{key:bad})},'A')


def test_receipt(tmp_path):
    from peer607 import fixture607 as run
    from peer607.fixture507_read import manifest
    orders=manifest(match.encode(match.receipt()))
    with (tmp_path/'invented.txt').open('xb') as out:
        run.emit(out,'START',code={'seen':False})
        run.emit(out,'VERIFIED',files=orders)
        run.emit(out,'SUCCESS',result=v.assess(sample()))
        assert out.tell()<=run.MAX
        with pytest.raises(AssertionError):
            run.emit(out,'ERROR',reason='x'*run.MAX)
    with pytest.raises(ValueError):
        run.run('02','fake')
