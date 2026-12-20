"""Reconcile printed counts, signs and tables solely with the signed triple review."""
from decimal import Decimal as D
from collections import Counter
import re
from audit06.triple_print import read,verify,S5,AXES

PIN='88fad43766f8042c73b74162a48cb28ae35f04a38d2ff36bb0e0fb3c1a000ead'


def check():
    books,pairs,result=read(PIN)
    assert verify(books,pairs,result)[0]==3998 and result['distinct']==74
    assert {tuple(k.split('/')[1] for k in row) for row in result['duplicates']}=={
        ('REF118',)*3,('E_REF',)*3}
    doc=(S5/'REVISION06.md').read_text()
    assert len(doc.splitlines())<=500
    for target in re.findall(r'\]\(([^)]+)\)',doc):
        assert (S5/target).is_file()
    tables=[]
    for group in re.findall(r'(?m)(?:^\|.*\n)+',doc):
        tables.append([[f.strip() for f in line.split('|')[1:-1]] for line in group.splitlines()[2:]])
    assert list(map(len,tables))==[9,3,9]
    compared=0
    for sheet,role in zip(tables,('direct','again','evening')):
        results=[q for q in pairs if q['part']=='R' and q['role']==role and
                 q['source'].startswith('E_')==(role=='evening')]
        assert len(results)==len(sheet)
        for q,line in zip(results,sheet):
            def pp(k):
                return D(q[k])*100
            row=[q['n1'],q['n0']]
            if role=='direct':
                tag=f"{q['round']:02d}/{q['source']}−{q['other']}"
                row+=[pp('frequency'),pp('rate'),-pp('fee'),pp('net'),pp('adj')]
            elif role=='again':
                tag=q['source']+' к '+q['other']
                row+=[q['r1'],q['r0'],pp('frequency'),pp('rate'),pp('adj')]
            else:
                tag=f"{q['round']:02d}/{q['book']}"
                row=[q['n'],q['active'],pp('exp')/1765,pp('net'),pp('xs'),pp('k'),pp('adj')]
            assert tag==line[0]
            assert [round(D(x),4) for x in row]==[D(v.replace('−','-').replace(',','.')) for v in line[1:]]
            compared+=len(row)
    assert compared==147
    primary=[q for q in books.values() if q['raw'] in ('A','B','C')]
    all_day=[q for q in books.values() if q['family']=='day']
    assert len(all_day)==36 and len(primary)==9
    for population,totals in [(primary,(8,32,189,70)),(all_day,(25,114,744,109))]:
        annual,pre,months,zero=zip(*[(w['year'][0],w['year_gross'],*w['month'][:2])
                                    for w in [q['parts']['R'] for q in population]])
        assert tuple(map(sum,[annual,pre,months,zero]))==totals
    assert sum(D(q['parts']['R']['gross'])>0 for q in all_day)==16
    positive=set()
    for q in all_day:
        n,k=q['round'],q['raw']
        joint=books[n,'E_'+k]
        base=books[n,'E_REF']
        assert all(D(base[f])>D(joint[f]) for f in AXES)
        assert D(q['parts']['R']['net'])<0
        for p in ('R1','R2'):
            state=q['parts'][p]
            assert D(state['k'])<0
            if D(state['net'])>0:
                positive.add((n,k,p))
    assert positive=={(6,k,'R2') for k in ['TA','TC','A']}
    direct=[q for q in pairs if q['role']=='direct' and not q['source'].startswith('E_')]
    assert sum(2*D(q['frequency'])>D(q['net']) for q in direct if q['part']=='R')==8
    for p,want in [('R',(9,9,9,7,4)),('R1',(9,9,9,8,3)),('R2',(7,7,8,7,5))]:
        assert tuple(sum(D(q[k])>0 for q in direct if q['part']==p)
                     for k in ('net','xs','k','gross','adj'))==want
    durable=Counter((q['round'],q['source']) for q in direct if q['part']!='R' and D(q['adj'])>0)
    assert {k for k,count in durable.items() if count==2}=={(4,'A'),(4,'B')}
    for q in pairs:
        if q['role']=='evening':
            assert max(D(q[k]) for k in ('adj','adjx','k'))<0
        if q['role']=='composition':
            assert q['n']==0 and abs(D(q['net']))<=D('1e-14')
    return compared,len(all_day),len(positive),len(direct)


if __name__=='__main__':
    if not __debug__:
        raise ValueError('checks required')
    print('PASS',check())
