"""Recompute the numbers in the two manually typeset reports from the published aggregates."""
from decimal import Decimal as D
from aggregate import load,group,S5
from tables import PIN,document,OUT


def tables(name):
    result=[]
    for line in (S5/'report03'/name).read_text().splitlines():
        if line.startswith('|---'):
            result.append([])
        elif line.startswith('| ') and line[2:].split(' |',1)[0] not in (
            'Пара','Порядок','Дневная книга','Единица смены знака','Добавление к E_REF',
            'Путь','Книга','Группа'):
            result[-1].append([x.strip().replace('**','') for x in line[1:-1].split('|')])
    return result


def compare(rows,data):
    n=0
    assert len(rows)==len(data),(len(rows),len(data))
    for row,(label,values) in zip(rows,data):
        assert label==row[0],(label,row)
        printed=[q.replace(' ','').replace('−','-').replace(',','.') for v in row[1:]
                 for q in v.split(' / ')]
        assert len(printed)==len(values),(values,printed)
        for field,v in zip(printed,values):
            if isinstance(v,str) or v is None:
                assert field==(v or 'нетоценки').replace(',','.'), (field,v)
                continue
            assert not isinstance(v,float)
            x=D(field)
            assert x==D(v).quantize(x),(label,x,v)
            n+=1
    return n


def reports(t):
    assert document(t)==OUT.read_text()
    a,b,c,d,e,f=tables('REPORT.md')
    h,i,j,k,l,m,n=tables('PATH.md')
    support=group(t['support'],'book part')
    clk=group(t['clock'],'book part')
    score=group(t['scores'],'book')
    sl=group(t['slices'],'book group label')
    delta=group(t['differences'],'a b part')
    tail=group(t['tail'],'book top')
    trade=group(t['trades'],'book group label')
    hours=group(t['hours'],'book hour')
    risk=group(t['risk'],'a b part basis')
    names=['A','B','C']
    all_names=names+['E_REF','E_A','E_B','E_C']
    num=0
    orders,visits,records,books,shared=[],[],[],[],[]
    def sides(row,k):
        return [row[s+'_'+k] for s in ('yes','no')]
    def raw(name,r):
        q=clk[name,r]
        return q['entry_net']*17*10000*2001/(2000*q['n'])
    for name in ['Q',*names]:
        w=sl[name,'total','R']
        money=sum(clk[name,z]['k'] for z in ('R1','R2'))
        books.append((name,[w['buy'],*(100*x for x in (w['net']+w['fee'],w['fee'],w['net'],w['xs'],money))]))
        if name=='Q':
            continue
        for part in ('R1','R2'):
            q=support[name,part]
            orders.append((name+'−'+name+'R',[part,*sides(q,'raw_n'),*sides(q,'matched_n'),
                *sides(q,'matched_dates'),*sides(q,'matched_tickers'),q['common'],q['weight'],
                raw(name,part)-raw(name+'R',part),q['contrast']*10000]))
        r1,r2=[support[name+'_visits',z] for z in ('R1','R2')]
        visits.append((name,[dict(A='nL,nM',B='nH,nL',C='nD,nL')[name],
                        *sides(r1,'matched_dates'),*sides(r2,'matched_dates'),r1['weight'],r2['weight'],
                        r1['contrast']*10000,r2['contrast']*10000]))
        z=delta['E_'+name,'E_REF','R']
        w=score['E_'+name,]
        passed=sum(w['gate_'+key] for key in ('sh','positive','w5','dd','measure'))
        hits=sum(w['target_'+key] for key in ('sh','annual','dd','days'))
        shared.append(('E_'+name,[*(100*z[key] for key in ('gross','net','xs','k')),f'{passed}/5',f'{hits}/4']))
    for part in ('R1','R2'):
        for label,key in [('D→L','CP_direct'),('L→D','CP_reverse')]:
            q=support[key,part]
            records.append((label,[part,*sides(q,'raw_n'),*sides(q,'matched_n'),q['weight'],
                                   None if q['contrast'] is None else 10000*q['contrast']]))
    for rows,vals in [(a,orders),(b,visits),(c,records),(d,books),(f,shared)]:
        num+=compare(rows,vals)
    assert len(e)==2
    for row in e:
        size=int(row[1])
        q=group(t['search'],'book masks')['B',size]
        for field,key in zip(row[2:],('raw','holm','maxT')):
            ratio,number=field.split(' = ')
            top,base=map(int,ratio.split('/'))
            assert size==base and D(top)/base==q[key]==D(number.replace(',','.'))
            num+=3
    delays,price,marks,regimes,pairs,tails,funds=[],[],[],[],[],[],[]
    for name in ['Q',*names]:
        y=[r for r in t['delay'] if r['book']==name]
        paid=sum(r['paid'] for r in y)
        def events(q):
            return sum(r['n'] for r in y if r['reason']==q)
        delays.append((name,[sum(r['n'] for r in y),events('BAN'),events('EXPIRED'),paid,events('LATE_EXIT'),
                             10000*sum(r['logsum'] or D(0) for r in y)/paid]))
        if name=='Q':
            continue
        w=sl[name,'total','R']
        before=(w['net']+w['fee'])*170000*2001/(2000*paid)
        price.append((name,[w['gi']*100,w['b']*100,before,before-10,
                            *(hours[name,z]['net']*100 for z in (1,2))]))
    for name in all_names:
        if name in all_names[:4]:
            z=trade[name,'all','R']
            marks.append((name,[z['winners'],z['n'],z['bars_p50'],*(z[key]*10000 for key in
                          ('net_p5','net_p50','net_p95','lo_p50','hi_p50','three_p50')),z['three_n']]))
        tails.append((name,[*(tail[name,v]['left']*100 for v in (1,5,10)),score[name,]['w5']]))
        y=[r for r in t['funds'] if r['book']==name and not r['buy']]
        funds.append((name,[sum(r['n'] for r in y),max(r['largest_deficit'] for r in y)]))
    for label,field in zip(('Режим − / +','Колебания ниже / выше','Оборот ниже / выше'),('regime','vol','liq')):
        regimes.append((label,[100*sl[name,field,tag]['net'] for name in names for tag in ('-1','1')]))
    for left,right in [('A','B'),('A','C'),('B','C')]:
        both=[r for r in t['intersections'] if r['group']==left+'+'+right and r['book']==left]
        cal,over=[risk[left,right,'R',basis] for basis in ('calendar','overlap')]
        pairs.append((left+' и '+right,[sum(x['n'] for x in both),sum(x['negative'] for x in both),
                    cal['joint_losses'],cal['corr'],over['n'],over['corr']]))
    for rows,vals in [(h,delays),(i,price),(j,marks),(k,regimes),(l,pairs),(m,tails),(n,funds)]:
        num+=compare(rows,vals)
    return num


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(reports(load('R',PIN)))
