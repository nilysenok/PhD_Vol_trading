"""Small invented examples of operating constraints, strata and cash cancellations."""
from decimal import Decimal as D
from fractions import Fraction as Q
import json
import pytest

from audit07 import panels as v, tables as m
from audit07.files import KEYS


def empty():
    t={k:[] for k in KEYS}
    t['slices']=[dict(book=k,group='year',label=str(y),net=0) for k in v.BOOKS for y in range(2015,2022)]
    t['slices']+=[dict(book=k,group='total',label='R',net=0) for k in v.BOOKS]
    t['targets']=[dict(book=k,part=p,axis=a,rights=0,buys=0,campaigns=0,sold_candidates=0,
        held_gross=0,held_net=0,carry=0,censored=0,gross=0,net=0,night_gross=0,night_fee=0,target=1,
        upper_gross=0,upper_net=0,pre_gap=-1,net_gap=-1,day_only_net_gap=-1,need_gross=None,need_paid=None)
        for k in v.PATHS for a in ('entry','financial') for p in v.REG]
    return t


def test_empty(tmp_path,monkeypatch):
    x=empty()
    pages=v.build(x)
    assert len(pages)==9
    monkeypatch.setattr(m.p,'HOME',tmp_path.resolve())
    assert m.emit_pages(pages,False)['written']==0 and not list(tmp_path.iterdir())
    before=m.emit_pages(pages,True)
    assert before['written']==9 and before['charged']<m.MAX_PAGES
    with pytest.raises(AssertionError):
        m.emit_pages(pages,True)


def test_one():
    x=empty()
    axes='sh annual dd days'.split()
    x['scores']=[dict(book='A',trades=1,sh=1,annual=1,dd=0,days=80,w5=0,measure=0,
                     exposure=1,dominated=None,**{'target_'+k:True for k in axes},
                     **{'gate_'+k:None for k in ('sh','positive','w5','dd','measure')})]
    x['clock']=[dict(book='A',part='R1',net=0,n=1,fee=1,funding=0,x=0,k=0,reduced=0,clean=0,censored=0,rollover=0)]
    x['stage']=[dict(book='A',part='R1',eligible=6,sufficient=4,required='INSUFFICIENT',
              year_sufficient=4,year_eligible=24,years='INSUFFICIENT',day=None,money=False,
              failed='Q',no_fills='',decision='REJECT',combined_status='REJECT')]
    x['adjustment']=[dict(masks=16,book='A',observed=D('0.0001'),n=1,nmax=2,raw=D(1)/16,
              maxT=D(2)/16,holm=D(3)/16,N=None,binary=None,search=None)]
    assert 'INSUFFICIENT' in v.levels(x).decode()


def test_windows():
    x=empty()
    x['gap']=[dict(part='R1',key='time_W',value=json.dumps([0,0,1,1,2,2,2,1,True,40]),n=1),
              dict(part='R1',key='change_B',value=json.dumps([3,False,True,True,False,None,'OLD']),n=2)]
    x['barriers']=[dict(part='R1',mask=None,cause='ban',total=2,failures=1,lost=0,left=1,step=11)]
    x['funnel']=[dict(book='A',part='R1',ready=0,price=0,ban6=0,rights=0,blocked=0,submitted=0,
                      ban8=0,expired=0,pending=0,bought=0,sold=0,censored=0)]
    out=v.windows(x).decode()
    assert '| R1 | W | 1 | 0 | 0 | 0 | 0 | 1 |' in out and '| R1 | B | T | 0 | 2 | 0 | 2 |' in out


def test_right_edge():
    x=empty()
    base=dict(part='R2',book='B',n=1)
    x['reserve']=[dict(base,n=3,kind='DAY',accepted=2,wanted=1,strict=0,denied=1,need_full=1,
                       reserve_denied=2,full_deficit=D('.05'),retained_net=0)]
    terms=['closing',*v.LEGS,'before','j','r','above','after_j','holding','noon','after_noon']
    path=dict(base,no7_sum=1)
    for k in terms:
        n=int(k not in ('holding','after_noon'))
        path.update({k+'_sum':D('.01') if n else None,k+'_n':n})
    x['path']=[path]
    x['timing']=[dict(base,hold_minutes_n=0,hold_minutes_sum=None)]
    x['components']=[dict(base,kind='DAY',net=-1,gross=0,fee=1)]
    out=v.timing(x).decode()
    assert 'B | R2 | DAY | 3 | 2 | 1 | 1 | 1 | 0,0500 | 2 | 1 | 1 | 0 | 0' in out
    x['reserve'][0]['denied']=0
    with pytest.raises(AssertionError):
        v.timing(x)


def condition(nonzero):
    x=empty()
    key=dict(book='B_T',part='R1')
    r=dict(key,weight=nonzero*2,required=True,contrasts=None,sign=None,fresh=None,exact=None,
        status='INSUFFICIENT',**{f'{k}{i}_{z}':2*nonzero for k in ('raw','matched') for i in (0,1)
                                 for z in ('n','dates','tickers')})
    for i in (0,1):
        for stage in ('before','kept','lost','weighted'):
            n=2*nonzero*int(stage!='lost')
            q=dict(key,side=i,stage=stage,n=n)
            value=Q(3+i,1000)
            for k,w in dict(gross=value+Q(1,1000),fee=Q(1,1000),money=value,rf=Q(i,500),
                            x=value-Q(i,500)).items():
                q['nominal_'+k]=str(w) if n else None
            x['shapes'].append(q)
    if nonzero:
        r.update(contrasts=json.dumps([{'ratios':[['1','1000']]*3}]),sign=1,fresh=1,exact=1)
    x['support']=[r]
    x['complete']=[dict(r)]
    x['exclusions']=[dict(r,excluded=k) for k in (*v.YEARS['R1'],*map(str,range(17)))]
    return x


@pytest.mark.parametrize('bad',['money','rf','x','sign','contrasts','none','paper'])
def test_exact_conditional(bad):
    t=condition(True)
    out=v.conditional(t).decode()
    assert '+ + +' not in out and '+++ | 10,000000 | −10,000000' in out
    assert '··· | — | —' in v.conditional(condition(False)).decode()
    if bad in ('money','rf','x'):
        t['shapes'][-1]['nominal_'+bad]='1/100000000000000000'
    elif bad=='none':
        t=condition(False)
        t['support'][0]['sign']=0
    elif bad=='paper':
        t['exclusions'].pop()
    else:
        t['support'][0][bad]=0 if bad=='sign' else json.dumps([{'ratios':[['99999999999999','100000000000000000']]}])
    with pytest.raises(AssertionError):
        v.conditional(t)


def test_upper():
    t=empty()
    u=t['targets'][0]
    u.update(buys=3,rights=4,sold_candidates=2)
    for k in ('net','x'):
        t['maxima'].append(dict(book=u['book'],part=u['part'],criterion=k,n=2,buys=3,
                           net_positive=1,x_positive=0,net_zero=0,net_negative=1))
    part='4 | 3 | 2 | 1 | 1 | 25,0000 | 50,0000'
    assert part in v.targets(t).decode()
    u['sold_candidates']=3
    with pytest.raises(AssertionError):
        v.targets(t)


def two():
    out=[]
    for i,k in ((1,'B'),(0,'BY')):
        out.append(dict(a='B',b='BY',part='R1',axis='entry',side=i,kind='DAY',book=k,
            state='COMMON',reason_left='FILLED',reason_right='FILLED',keys=2,n=2,rights=2,accepted=2,
            strict=2-i,dates=1,papers=2,minutes=300,share=D('.2'),nominal=2*v.SLOT,
            gross=3,fee=1,net=2,rf=D('.1'),x=D('1.9'),unit_net=1/v.SLOT,
            unit_x=D('.95')/v.SLOT,marginal=0))
    return out


@pytest.mark.parametrize('bad',['strict','state','n','dates','nominal','unit_x','keys','one','twice'])
def test_nested(bad):
    t={'margins':two()}
    values=v.marginal(t,'R1')
    assert '1/2 |' in values['MARGIN_R1_1.md'].decode()
    if bad=='one':
        t['margins'].pop()
    elif bad=='twice':
        t['margins']*=2
    else:
        for q in t['margins']:
            q[bad]='CHANGED' if bad=='state' else (1 if bad=='keys' else 3)
    with pytest.raises(AssertionError):
        v.marginal(t,'R1')


def test_overflow():
    rows=[dict(v,reason_left=str(i)) for i in range(451) for v in two()]
    t={'margins':rows}
    documents=v.marginal(t,'R1')
    assert len(documents)==2 and max(len(v.splitlines()) for v in documents.values())<500


def test_exchange():
    q=dict(a='B',b='Q',part='R1',axis='financial',left_n=3,right_n=5,gross=-1,saved=2,
           ratio=2,ratio_exact="2",left_x=-2,right_x=-3,delta=1,frequency=0,quality=1,same_net=None,same_x=None)
    for k in ('left','right'):
        for f in ('strict','strict_net','strict_rf','strict_x'):
            q[k+'_'+f]=0
    assert '2,0000' in v.exchange(dict(exchange=[q])).decode()


@pytest.mark.parametrize('bad',['name','size','missing','lines'])
def test_panel_limits(bad):
    pages=v.build(empty())
    if bad=='name':
        pages['../other.md']=b'no'
    elif bad=='size':
        pages['more.md']=b'a'*m.MAX_PAGES
    elif bad=='lines':
        pages['more.md']=b'a\n'*501
    else:
        pages.pop('EXCHANGE.md')
    with pytest.raises(AssertionError):
        m.emit_pages(pages,False)


def old_record(monkeypatch,root):
    monkeypatch.setattr(m,'HERE',root)
    monkeypatch.setattr(m,'TEMP',root)
    monkeypatch.setattr(m,'code',lambda:{'audit':{'test':1}})
    raw=[dict(event='START',calls=0,mode='fixtures',num='01',pin=m.p.PREVIOUS,
              code={'test':1},inputs=m.FIX)]
    case=empty()
    for mode in m.FIX:
        d=dict(calls=0,mode=mode,original={'x':'a'},copy={'x':'a'},dates=[1]*7)
        raw+=[dict(d,event='MASKS',rows=6,fields=m.p.MASKS,N=None),
              dict(d,event='PAIR',comparison=dict(tables=44,masks=6),sha=m.p.fingerprint(case))]
    raw.append(dict(event='SUCCESS',calls=0,files=132))
    return raw,case


@pytest.mark.parametrize('bad',['','scope','size','order','fields','sha','digest','extra','calls','original','status'])
def test_end_to_end(monkeypatch,tmp_path,bad):
    raw,t=old_record(monkeypatch,tmp_path.resolve())
    if bad=='scope':
        raw[0]['mode']='R'
    if bad=='size':
        raw[4]['comparison']['masks']=5
    if bad=='order':
        raw[1]['mode']='positive'
    if bad=='fields':
        raw[1]['fields']={}
    if bad=='sha':
        raw[4]['sha']='0'*64
    if bad=='extra':
        raw.append(raw[-1])
    if bad=='calls':
        raw[-1]['calls']=1
    if bad=='original':
        raw[4]['original']={'new':2}
    if bad=='status':
        raw[-1]['event']='ERROR'
    data=b''.join((json.dumps(x)+'\n').encode() for x in raw)
    (m.HERE/'public_fixtures_01.jsonl').write_bytes(data)
    log=m.HERE/'tables_fixtures_01.jsonl'
    def read(key,sha,prior):
        assert json.loads(log.read_bytes().splitlines()[0])['event']=='START' and sha==m.FIX[key]
        return t,1695744
    monkeypatch.setattr(m.p.a,'load',read)
    monkeypatch.setattr(m.p,'originals',lambda x:{'x':'a'})
    monkeypatch.setattr(m.p,'audit_masks',lambda x,n:[1]*7)
    if bad:
        with pytest.raises(AssertionError):
            m.run('fixtures','01','a'*64 if bad=='digest' else m.digest(data))
        assert json.loads(log.read_bytes().splitlines()[-1])['event']=='ERROR'
    else:
        m.run('fixtures','01',m.digest(data))
        messages=list(map(json.loads,log.read_bytes().splitlines()))
        assert [x['event'] for x in messages]==['START','PRINT','PRINT','PRINT','SUCCESS']
        assert all(m['written']==0 for m in messages[1:-1])
        assert len(list(tmp_path.iterdir()))==2
    before=log.read_bytes()
    with pytest.raises(FileExistsError):
        m.run('fixtures','01',m.digest(data))
    assert before==log.read_bytes()


@pytest.mark.parametrize('args',[('R','R','1'*64),('positive','01','1'*64),('R','01','x'*64)])
def test_bad_entry(args):
    with pytest.raises(ValueError):
        m.run(*args)
