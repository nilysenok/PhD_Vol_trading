"""Self-contained synthetic checks for R11. No file or archive dependencies."""
from datetime import date,timedelta
from fractions import Fraction as Q
import itertools
import math
import pytest
import certified
import cells

JAN=date(2019,1,1)
FEB=date(2019,2,15)


def example(y=(1.,2.,3.,1.),f=None):
    if f is None:
        f=[[1.,2.,3.]]*len(y)
    rows=[(d,d+timedelta(days=22)) for d in [JAN,JAN+timedelta(days=1),FEB,FEB+timedelta(days=1)]]
    return ('AAA',1,len(y),1,rows,y,f)


def run(y=(1.,2.,3.,1.),f=None):
    return cells.cell(example(y,f))


def test_decimal_outer():
    from decimal import Decimal as D, localcontext
    g=certified.Grid(96)
    with localcontext() as ctx:
        ctx.prec=180
        for y,f in itertools.product([1.,2.,1.0000000000000002,.001,1e8,1e-8],repeat=2):
            lo,hi=g.loss(y,f)
            x=D.from_float(y)/D.from_float(f)
            assert lo<=(x-1-x.ln())*g.scale<=hi
    for v in [0.,-1.,math.nan,math.inf]:
        with pytest.raises(ValueError):
            g.loss(v,1.)


def test_constant_experts_and_tie_certificate():
    c=run(f=[[1.,1.,1.]]*4)
    assert c['star']['indices']==[0,1,2] and c['star']['Q0P1']==[]
    assert c['H']['joint']==[0,1,2]
    c=run(y=[1.]*4,f=[[1.,2.],[2.,1.]]*2)
    for star in [c['star'],c['H']['starA'],c['H']['starB']]:
        assert star['indices']==[0,1] and star['Q0P1']==[1]
    assert c['H']['rho'][0]==0


def test_almost_tied_needs_higher_grid():
    c=run(y=[1.]*4,f=[[math.nextafter(1.,2.),1.]]*4)
    assert c['bits']>96 and c['star']['indices']==[1]
    assert c['star']['gap']>0


def test_fold_boundaries_and_same_target_across_cells_and_year():
    for q,(m,d) in enumerate([(2,15),(5,16),(8,16),(11,16)],1):
        cut=date(2019,m,d)
        assert cells.calendar(cut-timedelta(days=1))==(q,cut)
        assert cells.calendar(cut)==(q,cut)
    d=date(2020,1,3)
    keys=[('A',date(2019,12,24),d),('B',date(2019,10,25),d),
          ('A',date(2019,3,28),date(2019,4,30)),('B',date(2019,4,1),date(2019,4,30))]
    dates=[k[1:] for k in keys]
    assert cells.grouping(dates,'D')=={'2019-04-30':[2,3],'2020-01-03':[0,1]}
    assert cells.grouping(dates,'M')['2019-12']==[0]
    with pytest.raises(ValueError):
        cells.grouping([(JAN,JAN)],'D')


def test_empty_train_and_unidentified_half():
    f=[[1.,2.,3.]]
    y=[3.]
    costs=[certified.Grid(96).row(3.,f[0])]
    hstar=certified.extreme(costs[0],[0],y,f)
    out=cells.exclude('D',[(JAN,FEB)],y,f,costs,costs[0],hstar)
    r=out['folds'][0]
    assert r['empty'] and r['j']==0 and r['train']['indices']==[0,1,2]
    assert r['best']['indices']==[2] and r['worst']['indices']==[0]
    with pytest.raises(ValueError,match='half'):
        cells.cell(('AAA',1,1,1,[(JAN,FEB)],y,f))


def test_stable_and_empty_month():
    c=run(y=[1.]*4)
    assert len(c['M']['folds'])==2  # no March
    for key in ['D','M']:
        assert all(r['train']['indices']==[0] for r in c[key]['folds'])
        assert c[key]['raw']['D0']==(0,0)


def test_selection_does_not_depend_on_removed_response():
    c,d=run(),run(y=[1e6,2.,3.,1.])
    for key in ['D','M']:
        assert c[key]['folds'][0]['train']==d[key]['folds'][0]['train']
        assert c[key]['folds'][0]['parts']['D0']!=d[key]['folds'][0]['parts']['D0']


def test_permutation_and_unequal_m17():
    keys=[('A',JAN,FEB),('A',FEB,FEB+timedelta(days=2)),
          ('B',JAN,FEB),('B',FEB,FEB+timedelta(days=10)),('B',FEB+timedelta(days=1),FEB+timedelta(days=12))]
    y=[1.,1.,2.,2.,2.]
    f=[[1.]]*len(keys)
    def calc(keys,y,f):
        answer=list(map(cells.cell,cells.tasks(keys,y,f)))
        return answer,cells.combine(answer)
    c,b=calc(keys,y,f)
    assert (c,b)==calc(keys[::-1],y[::-1],f[::-1])
    assert float(b['C_H'][0])==pytest.approx((1-math.log(2))/2)
    assert b['R11H_rho'][0]==0


def test_opposite_minima_and_parallel_lines():
    cert=certified.envelope([0,5,10,5],[5,0,5,0])
    assert cert['lam']==Q(1,2) and cert['value']==Q(5,2)
    assert cert['pi']==[(1,Q(1,2)),(0,Q(1,2))]
    cert=certified.envelope([0,1,100],[100,1,0])
    assert cert['value']==1 and cert['pi']==[(1,Q(1))]
    assert certified.envelope([0],[3])['value']==3
    assert certified.envelope([3],[0])['value']==3


def test_exact_envelope_against_all_pair_intersections():
    for ab in itertools.product(range(3),repeat=6):
        a,b=ab[:3],ab[3:]
        s=[x-y for x,y in zip(a,b)]
        pts=[Q(0),Q(1)]
        for j,k in itertools.combinations(range(3),2):
            if s[j]!=s[k]:
                v=Q(b[k]-b[j],s[j]-s[k])
                if 0<=v<=1:
                    pts.append(v)
        best=max(min(r+t*u for r,u in zip(b,s)) for t in pts)
        assert certified.envelope(a,b)['value']==best


def test_extrema_of_distinct_ties_by_explicit_choices():
    y=[1.]*4
    f=[[1.,2.,3.],[2.,1.,3.],[1.,2.,2.],[1.,2.,2.]]
    c=run(y,f)
    assert c['M']['folds'][1]['train']['indices']==[0,1]
    for key in ['D','M']:
        folds=c[key]['folds']
        low=certified.Grid(c['bits'])
        opts=[]
        for policy in itertools.product(*(r['train']['indices'] for r in folds)):
            outcomes=[low.loss(y[k],f[k][j]) for r,j in zip(folds,policy) for k in r['F']]
            opts.append(tuple(map(sum,zip(*outcomes))))
        assert min(opts)==c[key]['raw']['Dminus']
        assert max(opts)==c[key]['raw']['Dplus']


def test_output_encoding_and_registry(monkeypatch):
    import csv
    import io
    import json
    from pathlib import Path
    import run as cli
    class Buffer(io.StringIO):
        def __exit__(self,*args):
            pass
    outputs={}
    def create(path,mode):
        assert mode=='x' and path.name not in outputs
        outputs[path.name]=Buffer()
        return outputs[path.name]
    data=run()
    parsed=json.loads(json.dumps(data,default=cli.encode))
    assert Q(parsed['H']['upper']['value'])==data['H']['rho'][1]
    monkeypatch.setattr(Path,'open',create)
    cli.records(Path('.'))
    cli.write_bounds(Path('.'),cells.combine([data]))
    def records(key):
        return list(csv.DictReader(io.StringIO(outputs[key].getvalue())))
    a=records('register.csv')
    b=records('bounds.csv')
    assert len(a)==3 and sum(int(row['numbers']) for row in a)==24
    assert len(b)==13 and sum(bool(row['status']) for row in b)==6
    for row in b:
        assert Q(row['lower'])<=Q(row['upper'])


def test_one_market_day_touches_distinct_quarters_and_names():
    keys=[('A',JAN,FEB),('A',date(2019,3,29),date(2019,4,30)),
          ('B',date(2019,4,1),date(2019,4,30)),('B',date(2019,5,16),date(2019,6,25))]
    records=list(map(cells.cell,cells.tasks(keys,[1.]*4,[[1.,2.]]*4)))
    hits=[(c['ticker'],c['quarter']) for c in records for z in c['D']['folds']
          if z['key']=='2019-04-30']
    assert hits==[('A',1),('B',2)]
    assert cells.combine(records)['R11D_D0']==(0,0)


def test_different_j_with_same_exact_loss_and_other_identical():
    c=run(y=[1.]*4,f=[[1.,2.,1.],[2.,1.,2.]]*2)
    assert c['star']['indices']==[0,1,2] and c['star']['Q0P1']==[1]
    assert c['D']['folds'][0]['train']['indices']==[1]


def test_empty_training_not_a_zero_cost_assumption():
    f=[[1.,5.]]
    y=[5.]
    a=[certified.Grid(96).row(5.,f[0])]
    h=certified.extreme(a[0],[0],y,f)
    out=cells.exclude('M',[(JAN,FEB)],y,f,a,a[0],h)
    assert out['raw']['Dminus']==(0,0)
    assert out['raw']['D0'][0]>0
    assert out['raw']['D0']==out['raw']['Dplus']
