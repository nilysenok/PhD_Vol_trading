from copy import deepcopy
from decimal import Decimal as D
from fractions import Fraction as Q
import json
import pytest
from audit07.groups import check_cells,UNIT,NUMBERS,PARTS,YEARS,MONEY,ORDER,stages,status
from audit07.margins import levels,bound,comparisons


def same(x,y):
    assert abs(D(x)-D(y))<D('2e-12')


def fake():
    vals=[[Q(1,2),Q(1),Q(1)],[Q(2),Q(1),Q(1)]]
    means=json.dumps([[str(x) for x in v] for v in vals])
    row=dict(part='R1',book='A_J',label='A_J',combined=False,cells=1,weight=1,
             common=1,means=means)
    table=[]
    shapes=[]
    for i,c in [(0,2),(1,1)]:
        fields=dict(zip(NUMBERS,vals[i]+[Q(3),Q(1),Q(1,4),vals[i][0]-Q(1,4)]))
        cell=dict(side=i,opposite=3-c,mass=1,j=4,n=c,weight=str(Q(1,c)),ticker='T1',year=2018,
                  early=False,length=0)
        for name,x in fields.items():
            cell['sums_'+name]=str(x*UNIT*c)
            cell['mean_'+name]=cell['contribution_'+name]=str(x)
        table.append(cell)
        for phase in ('before','kept','lost','weighted'):
            n=0 if phase=='lost' else c
            q=dict(side=i,stage=phase,n=n,basis='AJ',tickers=int(n>0),dates=n,mass=1 if phase=='weighted' else n,
                   net=float(fields['money']*UNIT) if n else None)
            for name,x in fields.items():
                q['nominal_'+name]=str(x) if n else None
            shapes.append(q)
        for block in ('raw','matched'):
            row.update({f'{block}{i}_'+k:v for k,v in [('n',c),('tickers',1),('dates',c)]})
    names={'T1','T2'}
    absent=dict(weight=0,means=None)
    cuts={k:(absent if k in ('T1','2018') else row) for k in (*names,*YEARS['R1'])}
    return row,table,shapes,cuts,names


@pytest.mark.parametrize('bad',['weight','mass','sums_x','contribution_rf','nominal_x','nominal_money',
                                'exclude','other','date','side','basis','mean_money'])
def test_end_to_end(bad):
    row,table,shapes,cuts,names=fake()
    check_cells(row,table,shapes,cuts,names,same)
    if bad.startswith('nominal'):
        shapes[-1][bad]='0'
    elif bad in ('weight','sums_x','contribution_rf','mean_money'):
        table[0][bad]='0'
    elif bad=='basis':
        shapes[-1]['basis']='A'
    elif bad=='exclude':
        cuts['2017']=cuts['2018']
    elif bad=='other':
        cuts['T1']=row
    elif bad=='date':
        table[1]['year']=2017
    else:
        table[1][bad]=0
    with pytest.raises(AssertionError):
        check_cells(row,table,shapes,cuts,names,same)


def verify_stage():
    flags=dict(target_sh=0,target_dd=0,target_days=0,target_annual=0,gate_sh=0,gate_w5=0,gate_positive=0,
               gate_measure=None,gate_dd=None)
    t={k:[] for k in ('scores','stage','differences','support','exclusions')}
    clocks={}
    for pre in ('','E_'):
        for idea,controls in MONEY.items():
            name=pre+idea
            t['scores'].append(dict(flags,book=name))
            for part in PARTS:
                ordered=[pre+k for k in controls]+(['E_REF'] if pre else [])
                for ctrl in ordered:
                    t['differences'].append(dict(a=name,b=ctrl,part=part,net=1,xs=1,k=0,gross=1,clean=1))
                for k in (name,*ordered):
                    clocks[k,part]=dict(book=k,part=part,n=1,net=1,x=1)
                for label in ORDER[idea].split():
                    terms=dict(label=label,book=pre+label,status='SUPPORTED',agreement=True,sign=1,weight=1,part=part)
                    t['support'].append(terms)
                    for year in YEARS[part]:
                        t['exclusions'].append(dict(terms,excluded=year))
                n=len(ORDER[idea].split())
                py=n*len(YEARS[part])
                t['stage'].append(dict(book=name,part=part,control=ordered[0],primary=True,
                   net=1,gross=1,x=1,k=0,clean=1,day=True,day_fills=1,evening=True if pre else None,
                   required='POSITIVE',years='POSITIVE',eligible=n,sufficient=n,year_eligible=py,year_sufficient=py,
                   decision='POSITIVE',combined_status='POSITIVE',underpowered='',rejected='',unstable='',failed='',
                   no_fills='',money=True,target=0,reference=None))
    t['clock']=list(clocks.values())
    return t


@pytest.mark.parametrize('bad',['money','net','failed','primary','eligible','no_fills','day','year_sufficient',
                                'unstable','rejected','underpowered','decision','combined_status','reference'])
def test_stage_labels(bad):
    t=verify_stage()
    stages(t,same)
    row=t['stage'][-1]
    row[bad]='changed' if isinstance(row[bad],str) else 42
    with pytest.raises(AssertionError):
        stages(t,same)


def test_costs():
    assert len(comparisons())==41
    v=dict(gross=3,gap=1,body=2,payout=0,fee=D('.0005')*D(float(UNIT)),turn=D(float(UNIT)),
           nominal=D(float(UNIT)),rf=D('.05'),strict=1,n=1,sides=1,load=2)
    v['net']=3-v['fee']
    v['x']=v['net']-v['rf']
    levels(v,same)
    for k in v:
        z=dict(v)
        z[k]+=1
        if k not in ('n','load'):
            with pytest.raises(AssertionError):
                levels(z,same)


def test_no_nominal():
    q=dict(part='R2',target=D('.918'),gross=0,fee=0,net=0,x=0,rf=0,night_fee=0,night_gross=0,buys=0,
           rights=1,campaigns=0,carry=0,need_paid=None,need_gross=None,required=None,frequency=None,
           upper_gross=0,upper_net=0)
    for key in ('actual_gap','pre_gap','net_gap','day_only_pre_gap','day_only_net_gap'):
        q[key]=-q['target']
    bound(q,same)
    for key in ('frequency','need_gross','need_paid','required'):
        with pytest.raises(AssertionError):
            bound({**q,key:0},same)
