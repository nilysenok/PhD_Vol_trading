"""Cross-check the incremental effect of a second attempt from signed aggregate tables."""
from itertools import product
from math import fsum

from audit_s505_release import BASE, HOME, BOOKS, PUBLISHED, demand, lines, read, table


PUBLIC = '1e5e04d367e5ef1014786972cbf4b41abc505ef2ff57ed8e8f5d30cc14e24104'
PARTS = ('R1','R2')
YEARS = tuple(str(y) for y in range(2015,2022))
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()


def data():
    root=HOME/'published505_R_01'
    start,end=lines(read(root.with_suffix('.jsonl'),PUBLIC))
    demand(start['event']=='START' and end['event']=='SUCCESS' and end['calls']==0,'scope')
    matrix=BASE/'published505_matrix_01'
    trial=lines(read(matrix.with_suffix('.jsonl'),PUBLISHED['matrix']))[-1]
    demand(len(end['files'])==35 and set(end['files'])==set(trial['files']),'published tables')
    def columns(folder,key,receipt):
        blob=read(folder/(key+'.jsonl'),receipt['files'][key]['sha'])
        return lines(blob.splitlines()[0])[0]['columns']
    tables={k:table(root,k,end['files'][k])[0]
            for k in ('ticker_year','components','reserve','clock','states','support')}
    for k in trial['files']:
        validate(k,columns(matrix,k,trial),columns(root,k,end),tables['support'])
    return tables


def validate(key,original,current,rows):
    if key!='support':
        demand(original==current,'changed columns')
        return
    fields='initial old new first_range repeat_range lag bars'.split()
    extra=[f+str(i) for i in (2,3) for f in fields]
    demand(original==current+extra,'support columns')
    groups=[r for r in rows if r['sides']==4]
    expected=product(('C_XX','C_YY','E_C_XX','E_C_YY'),PARTS)
    indexed(groups,('book','part'),expected)
    for r in groups:
        demand(r['weight']==r['common']==0 and r['status']=='INSUFFICIENT','nonempty intersection')
        demand(all(r[f'matched{i}_{c}']==0 for i,c in product(range(4),('n','dates','tickers'))),
               'matched values')
        demand(all(r[k] is None for k in ('means','sign','contrasts','contrast','fresh','exact')),
               'unavailable statistic')


def indexed(rows,keys,expect):
    result={tuple(r[key] for key in keys):r for r in rows}
    demand(set(result)==set(expect) and len(rows)==len(result),'keys')
    return result


def near(value,target):
    demand(abs(value-target)<2e-12,'aggregate mismatch')


def check(tables):
    by_year=indexed(tables['ticker_year'],('book','year','t'),product(BOOKS,YEARS,NAMES))
    clock=indexed(tables['clock'],('book','part'),product(BOOKS,PARTS))
    # REF118 has its own sizing. The 25 scaled books include its comparator E_REF.
    demand({r['book'] for r in tables['components']}==set(BOOKS)-{'REF118'},'scaled books')
    def total(rows,key):
        return fsum(r[key] for r in rows)
    def select(group,name,part):
        return [r for r in tables[group] if r['book']==name and r['part']==part]
    for (name,part),entry in clock.items():
        years=YEARS[:4] if part=='R1' else YEARS[4:]
        pairs=[by_year[name,y,t] for y,t in product(years,NAMES)]
        flow=select('components',name,part)
        for key,label in (('net','net'),('rf','funding'),('xs','x'),('fee','fee'),('buy','n')):
            near(total(pairs,key),entry[label])
        if name!='REF118':
            for key in ('n','net','fee','k'):
                near(total(flow,key),entry[key])
        near(entry['x'],entry['net']-entry['funding'])
    output={}
    for prefix,label,part in product(('','E_'),'ABC',PARTS):
        a,b=prefix+label,prefix+'N'
        candidate,base=clock[a,part],clock[b,part]
        change={k:candidate[k]-base[k] for k in ('n','net','fee','funding','x','k')}
        flow=select('components',a,part)
        repeats=[r for r in flow if r['kind']=='AGAIN']
        original=[r for r in flow if r['kind']!='AGAIN']
        for k in ('n','net','fee'):
            near(total(repeats,k),change[k])
            near(total(original,k),base[k])
        relief=base['net']-base['k']-total(original,'removed')
        near(change['k'],relief+total(repeats,'k'))
        accepted=select('reserve',a,part)
        split={}
        for state in 'XY':
            rows=[r for r in repeats if r['state']==state]
            cash=[r for r in accepted if r['kind']=='AGAIN' and r['state']==state]
            recorded=[r for r in select('states',a,part) if r['state']==state]
            for k in ('n','net','gross','fee'):
                near(total(rows,k),total(recorded,k))
            n=total(rows,'n')
            near(total(cash,'wanted'),n)
            near(n,sum(total(cash,k) for k in ('strict','wanted_lost','own_denial')))
            split[state]=(int(n),round(total(rows,'net')*100,7),round(total(rows,'k')*100,7),
                          int(total(cash,'strict')))
        output[a,part]=dict(change,relief=relief,states=split)
    return by_year,output


def decomposition(by_year):
    def effect(y,t,key):
        return fsum(s*by_year[name,y,t][key] for name,s in
                    (('E_C',1),('E_N',-1),('C',-1),('N',1)))
    cells={}
    for y,t in product(YEARS,NAMES):
        for k in ('buy','sell','net','fee','gn','gi','b','dv','u'):
            near(effect(y,t,k),0.)
        x,cost,days=(effect(y,t,k) for k in ('xs','rf','exp'))
        near(x,-cost)
        if abs(cost)>2e-12 or abs(days)>2e-12:
            demand(days<0 and cost<0,'exposure sign')
            cells[y,t]=[days,100*cost]
    return cells


def main():
    by_year,out=check(data())
    for name in ('C','E_C'):
        for part in PARTS:
            row=out[name,part]
            print(name,part,*[round(row[k]*100,7) for k in ('net','funding','x','k','relief')],
                  row['states'])
        print(name,'total',*[round(fsum(out[name,p][k] for p in PARTS)*100,7)
                             for k in ('net','funding','x','k')])
    cells=decomposition(by_year)
    delta=fsum(out['E_C',p]['x']-out['C',p]['x'] for p in PARTS)
    near(-fsum(amount for days,amount in cells.values()),100*delta)
    print(cells)


if __name__=='__main__':
    main()
