from synthetic import tests,guard,PROJECT,HERE,sha256
from scoring import *
import sys,json,time
SRC=PROJECT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
EXP={2016:(10955,'2016-12-30','48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b'),
     2018:(19557,'2018-12-29','71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc')}

def inputs():
    tests()
    test_selector()
    frames={}
    for year,(n,last,sha) in EXP.items():
        begin,end=pd.Timestamp('2014-01-01'),pd.Timestamp(year,12,31)
        assert year in (2016,2018)
        f=pd.read_parquet(SRC,columns=['ticker','date','rv'],filters=[('date','>=',begin),('date','<=',end)])
        f=f.sort_values(['ticker','date']).reset_index(drop=True)
        assert len(f)==n and set(f.ticker)==set(NAMES) and not f.duplicated(['ticker','date']).any()
        assert f.date.between(begin,end).all() and f.date.max()==pd.Timestamp(last)
        assert f.rv.ge(0).all() and f.rv.lt(float('inf')).all()
        assert sha256(pd.util.hash_pandas_object(f,index=False).values.tobytes()).hexdigest()==sha
        frames[year]=f
        print('SHA',year,n,sha)
    a=frames[2018]
    pd.testing.assert_frame_equal(frames[2016],a[a.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
    return {y:{t:z.set_index('date').rv.to_dict() for t,z in f.groupby('ticker')} for y,f in frames.items()}

def calibrate(source,book,cut,stored,common):
    by=defaultdict(list)
    for i,t,v,y in pairs(source,cut):
        assert t<v<cut
        by[i,str(t.to_period('Q'))].append((t,v,y))
    quarters=[str(q) for q in pd.period_range('2014Q1',cut.to_period('Q')-1,freq='Q')]
    Q=[q for q in quarters if all(by[i,q] for i in source)]
    for q in Q:
        for i in source:
            if (i,q) not in stored:
                vals=[(y,)+tuple(book[i,t][0][m] for m in L) for t,v,y in by[i,q]]
                stored[i,q]=estimate(vals)
    for q in quarters:
        if q in common:continue
        common[q]=[]
        mask={i:{v for t,v,y in by[i,q]} for i in source}
        for z,i in enumerate(source):
            a=by[i,q]
            common[q].append(dict(quarter=q,ticker=i,n=len(a),first_t=a[0][0] if a else None,
              last_t=a[-1][0] if a else None,first_v=a[0][1] if a else None,last_v=a[-1][1] if a else None,
              eligible=q in Q))
            for j in list(source)[z+1:]:
                union=len(mask[i]|mask[j])
                common[q].append(dict(quarter=q,ticker=i,other=j,n=union,shared=len(mask[i]&mask[j]),
                                  ratio=len(mask[i]&mask[j])/union if union else None))
    actions,split=frozen(list(source),Q,stored)
    return actions,split,Q,by

def test_selector():
    a=list(pd.date_range("2014-06-09",periods=320))
    test={"A":{t:float(n%5) for n,t in enumerate(a)},"B":{t:float(n%2) for n,t in enumerate(a) if n>=24}}
    cut=pd.Timestamp("2015-01-01")
    one=calibrate(test,history(test),cut,{},{});assert one[2]==['2014Q3','2014Q4']
    for src in [{i:{t:v for t,v in x.items() if t<cut} for i,x in test.items()},
                {i:{t:v if t<cut else 1e5 for t,v in x.items()} for i,x in test.items()}]:
        assert calibrate(src,history(src),cut,{},{} )[0]==one[0]
    assert set((i+j)%3 for i in (0,1,2) for j in (1,2))==set(range(3))
    assert {(i,(i+j)%3) for i in range(3) for j in (1,2)}=={(i,k) for i in range(3) for k in range(3) if k!=i}
    print('PASS common quarter, annual gate, labels truncation, all donor pairs')

def blocks(y):
    for q in pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'):
        yield str(q),q.start_time,(q+1).start_time
    yield str(y),pd.Timestamp(y,1,1),pd.Timestamp(y+1,1,1)

def freeze(data,dst):
    params=[];codes=[];forecasts=[];plan=[];overlap=[]
    for year,src in data.items():
        hist=history(src)
        cache={};common={}
        for block,cut,end in blocks(year):
            key=dict(branch=f'E{year}',block=block,h=22)
            frozen,split,Q,by=calibrate(src,hist,cut,cache,common)
            N,k,alpha,status_name=status(frozen)
            plan.append((key,year,cut,end,frozen,alpha,status_name,hist))
            for i,rv in src.items():
                code=frozen[i]
                codes.append(dict(key,ticker=i,**code,q_count=len(Q),cold=['zero_quarters','one_quarter','ready'][min(len(Q),2)],
                    N=N,k=k,alpha=float(alpha),status=status_name))
                for q in Q+list(split.get(i,{})):
                    num=len(by[i,q]) if q in Q else len(Q[::2]) if q=='odd' else len(Q[1::2]) if q=='even' else len(Q)
                    vals=cache[i,q] if q in Q else split[i][q]
                    for j,parts in zip(L,vals):
                        params.append(dict(key,ticker=i,quarter=q,j=j,n=num,U=parts[0].val(),K=float(parts[1])))
                for d in rv:
                    if not cut<=d<end:continue
                    levels,back=hist[i,d]
                    forecasts.append(dict(key,ticker=i,date=d,**{r:levels[code[r]] for r in ACTIONS},
                        **{'fb'+str(m):['window','expanding','prior'][back[m]] for m in L}))
            print('locked',year,block,flush=True)
        overlap.extend(dict(x,branch=f'E{year}') for vals in common.values() for x in vals)
    for f,records in [('codes',codes),('params',params),('forecasts',forecasts),('quarter_support',overlap)]:
        df=pd.DataFrame(records)
        if f!='quarter_support':
            early=df[df.block.isin([f'2015Q{v}' for v in range(1,5)])]
            assert not early.drop(columns=['branch']).drop_duplicates(keep=False).size
        df.to_csv(dst/(f+'.csv'),index=False)
    return plan

def evaluate(data,plan,dst):
    ledger=[];dates=[];diagnostics=[];labels=[]
    for key,year,cut,end,codes,alpha,state,hist in plan:
        print('assess',key,flush=True)
        src=data[year]
        obs=defaultdict(list)
        for t,rv in src.items():
            axis=sorted(rv)
            active=[]
            for n,d in enumerate(axis):
                if not cut<=d<end:continue
                tp=axis[n+22] if n+22<len(axis) else None
                if tp is None or tp>=end:
                    status='unavailable' if tp is None else 'outside'
                    labels.append(dict(key,ticker=t,date=d,tp=None,rv=None,status=status))
                else:
                    y=rv[tp]
                    labels.append(dict(key,ticker=t,date=d,tp=tp,rv=y,status='ok' if y>0 else 'zero'))
                    if y>0:active.append((d,tp,y))
            if not active:raise ArithmeticError('NA absent support, retain block')
            for d,tp,y in active:obs[tp].append((t,d,y,hist[t,d][0],F(1,17*len(active))))
        rows,days,marks=assess(obs,codes,alpha,len(key['block'])==4)
        ledger.extend(dict(key,**r) for r in rows)
        dates.extend(dict(key,**r) for r in days)
        for hyp,tests in [('A',[CONTRAST[0]]),('B',CONTRAST[1:3]),('C',CONTRAST[3:])]:
            external=len(key['block'])==4
            wins=marks[tests[0]]['wins'].copy()
            if hyp=='B':wins&=marks[tests[1]]['wins']
            ok=all(marks[z]['positive'] for z in tests)
            if hyp=='C':ok=ok and state=='split' and all(marks[z]['changed'] for z in tests[1:])
            if hyp=='A':ok=ok and marks['A/U']['alignment']
            prelim=bool(ok)
            if external:
                ok=ok and len(wins)>=9 and (hyp=='C' or all(marks[z]['within'] for z in tests))
            diagnostics.append(dict(key,hyp=hyp,external=external,n=len(wins),strict=prelim,passed=bool(ok)))
        for f,records in [('ledger',ledger),('dates',dates),('checks',diagnostics),('labels',labels)]:
            pd.DataFrame(records).to_csv(dst/(f+'.csv'),index=False)
    df=pd.DataFrame(ledger)
    assert len(df)==1068 and df.attempts.sum()==702 and not df.duplicated(['branch','block','h','kind','rule','ticker']).any()
    print(pd.DataFrame(diagnostics).groupby(['branch','external','hyp']).passed.sum())
if __name__=='__main__':
    dst=HERE/sys.argv[1]
    assert dst.parent==HERE
    dst.mkdir()
    data=inputs()
    plan=freeze(data,dst)
    evaluate(data,plan,dst)
