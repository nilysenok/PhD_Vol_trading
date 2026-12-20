"""Reconcile printed cells and registration documents. Never decode archive data."""
from decimal import Decimal as D
from pathlib import Path
import hashlib
import re
import json
from functools import lru_cache

if not __debug__:
    raise ValueError('checks required')
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'report07'
PROOFS={
    'shape07/shape01.jsonl':'8c993864b5850176937077fa57409f9903070b4e8035419820cc104b41596a6a',
    'audit07/tables_R_01.jsonl':'4f3b1c5642f74788fdcebcdd365a3f9213cc2e62b00dfcf2e55459438536928a',
    'narrative07/narrative01.jsonl':'021718fcbe813db11ca7901b6ef98e9c000f1731cf8c861c8b53864c6fda011f',
    'risk07/risk01.jsonl':'a444cf2482c3cc15c90be665fdbc3bc4fbedea60a1672c06cce6305cebe42a0c',
}


def checked(path,pin):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==pin
    return b.decode()


def pages():
    result={}
    for path,pin in PROOFS.items():
        first,body,last=map(json.loads,checked(ROOT/path,pin).splitlines())
        assert all(r['calls']==0 for r in (first,body,last))
        assert first['event']=='START' and last['event']=='SUCCESS'
        if 'pages' in last:
            files={k:v['sha'] for k,v in last['pages'].items()}
        else:
            files=body['sha']
        assert not result.keys()&files.keys()
        result.update(files)
    return result


@lru_cache(None)
def source(key):
    return checked(REPORT/key,links[key]) if key in links else (REPORT/key).read_text()


def parse(name):
    return [[x.strip() for x in line.split('|')[1:-1]] for line in source(name+'.md').splitlines()
            if line.startswith('| ')]


def find(table,key,cols):
    v,=[r for r in table if len(r)==cols and r[:len(key)]==key]
    return v


def num(x):
    return D(x.replace(' ','').replace('−','-').replace(',','.').replace('%',''))


def verify(values,src):
    global tests
    assert len(values)==len(src)
    for a,b in zip(values,src):
        x=num(a)
        assert abs(num(str(b))-x)<=(D('0.5')*D(10)**x.as_tuple().exponent
                                    if '.' in a or ',' in a else 0),(a,b)
        tests+=1


def numbers():
    report=parse('REPORT')
    results=parse('TABLES')
    assert len(report)==25
    cap=parse('CAPACITY')
    income=parse('INCOME')
    pairs=parse('EXCHANGE')
    ranks=parse('RANKS')
    for i,idea in enumerate('ABC'):
        a,b,c=[find(cap,[idea,k],14) for k in ('R','R1','R2')]
        r=report[i+1]
        assert r[0]==idea
        verify(r[1:],[a[3],a[5],a[6],a[9],a[11],a[13],b[11],c[11]])
        assert all(num(x[9])-num(x[11])==10 and num(x[11])<0 and num(x[13])<0 for x in (a,b,c))
        r=report[i+5]
        assert r[0]==idea
        u=find(cap,[idea,'R'],13)
        verify(r[1:],[a[8],u[6],u[5],u[7],u[11],u[12]])
        base=('AJ','BY','Q')[i]
        j=find(income,[idea,base,'R'],21)
        r=report[i+9]
        assert r[0]==idea+'−'+base
        verify(r[1:],[j[p] for p in (4,7,12,15,16,17,18)])
        for p,section in enumerate(('R1','R2')):
            k='E_'+idea
            d=report[13+i*2+p]
            assert d[:2]==[k,section]
            delta=find(pairs,[k,'E_REF',section],15)
            w=find(ranks,[k,'E_REF',section],16)
            verify(d[2:],[w[10],delta[10],w[13],delta[13]])
            assert all(num(x)<0 for x in d[2:])
    for r in report[20:]:
        a=find(results[:27],[r[0]],12)
        verify(r[1:],[*a[2:7],a[9].count('+'),a[10].count('+')])
    support=[r for r in parse('SUPPORT') if len(r)==16 and r[2] in ('да','доп.')]
    assert len(support)==80
    assert sum(r[2]=='да' for r in support)==56
    assert sum(r[8]=='+' for r in support)==22
    assert sum(r[9]=='+++' and r[8]=='+' for r in support)==12
    assert sum(r[9]=='···' for r in support)==22
    assert all(r[9] in ('+++','−−−','···') for r in support)
    leave=[r for r in parse('LEAVE') if len(r)==19 and r[2] in ('да','доп.')]
    assert len(leave)==160 and [sum(int(r[i]) for r in leave) for i in (4,5,6)]==[412,774,454]
    verdict=[r for r in results if len(r)==12 and r[-1]=='REJECT']
    assert len(verdict)==12 and all(r[10]=='REJECT' for r in verdict)
    units=0
    for p in ('R','R1','R2'):
        present=0
        rows=parse('UNIT_'+p)[1:]
        for r in rows:
            n=int(re.search(r'#L(\d+)',r[0]).group(1))
            old=source('MARGIN_'+p+'_1.md').splitlines()[n-1]
            row=[c.strip() for c in old.split('|')[1:-1]]
            assert r[1:6]==row[:5] and r[6]==row[8]
            for n,x,y in zip(*(s.split('/') for s in r[6:9])):
                present+=int(int(n)>0)
                assert (int(n)>0)==(x!='—')==(y!='—')
            units+=1
        assert present=={'R':187,'R1':187,'R2':183}[p]
        for book in ('E_A','E_B','E_C'):
            observed=[r for r in rows if r[1:4]==[book,'E_REF','NIGHT'] and r[6]!='0/0']
            entry,=observed
            n={'R':973,'R1':533,'R2':440}[p]
            assert entry[4:7]==['COMMON','FILLED/FILLED',f'{n}/{n}']
    assert units==579
    robustness()
    paths()
    print('Проверено чисел в отчёте',tests,'строк единиц',units,'решений',len(verdict))


def robustness():
    # Cross-check the printed claims, retaining the original precision of each source.
    names=parse('NAMES')
    timing=parse('TIMING')
    shared=parse('SHARED')
    table=parse('TABLES')
    masks=parse('MASKS')
    for axis,positive,negative in [('—',0,119),('Q',119,0)]:
        row,=[r for r in names if len(r)==10 and r[:3]==['C',axis,'R'] and r[4]=='оба']
        assert row[5]==f'{positive}/0/{negative}'
        assert (num(row[7])>0 if positive else num(row[9])<0)
    for k,i in enumerate('ABC'):
        for part in ('R1','R2','R'):
            x=find(shared,[i,part,'entire'],9)
            assert abs(num(x[5])-num(x[6])-num(x[7]))<=D('0.000015')
            assert num(x[6])<0
        loss=find(shared,[i,'R','joint_loss'],9)
        assert int(loss[3])==int(loss[4])==(69,3,64)[k] and num(loss[5])<0
        for book,kind,full,strict in [
              ('E_REF','NIGHT',973,642),('E_'+i,'NIGHT',973,(263,586,437)[k]),
              ('E_'+i,'DAY',(735,36,746)[k],(154,23,274)[k]),
              (i,'DAY',(735,36,746)[k],(82,25,128)[k])]:
            pair=[find(timing,[book,part,kind],14) for part in ('R1','R2')]
            assert sum(int(x[6]) for x in pair)==full
            assert sum(int(x[12]) for x in pair)==strict
            assert all(int(x[6])==int(x[11])+int(x[12]) for x in pair)
        for size in (128,16):
            rows=[r for r in masks if len(r)==8 and r[0]==str(size)]
            assert list(map(int,(r[1] for r in rows)))==list(range(size))
            orig=num(rows[0][3+k])
            item=find(table,[i,str(size)],11)
            assert sum(num(x[3+k])>=orig for x in rows)==int(item[3])
            assert sum(num(x[6])>=orig for x in rows)==int(item[4])
            assert num(item[9])==1 and int(item[8])==21082
    print('Проверены 6 масок, 12 сопоставлений кассы и 2 серии из 119 исключений')


def paths():
    tables=[parse(name)[1:] for name in ('PROFILE','MOVEMENT','LIFETIME')]
    assert all(len(table)==320 for table in tables)
    keys=set()
    for profile,moves,hold in zip(*tables):
        key=tuple(profile[:3])
        assert key==tuple(moves[:3])==tuple(hold[:3]) and key not in keys
        keys.add(key)
        for row,offset,length in [(profile,5,17),(moves,3,15),(hold,3,18)]:
            assert len(row)==length
            for field in row[offset:]:
                a,b,d=[num(x) if x!='—' else None for x in field.split(' / ')]
                if None in (a,b):
                    assert d is None
                else:
                    assert abs(a-b-d)<=D('1.5e-5')
        if key[2]=='weighted':
            for k in (6,10,11,12,13,16):
                val=profile[k].split(' / ')[2]
                assert val=='—' or abs(num(val))<=D('1e-5')
    income=[r for r in parse('INCOME') if len(r)==12 and r[:2]==['C','Q']]
    assert len(income)==7 and all(num(r[9])>0 for r in income)
    assert [r[2] for r in income if num(r[11])>0]==['2015']
    print('Проверено 3×320 условных строк, C−Q по годам 7/7 и при общей загрузке 1/7')


def final():
    files=[*links,'REPORT.md','VERIFY.md','REVISION.md']
    urls=set()
    for f in files:
        assert len(source(f).splitlines())<=500
        for dest in re.findall(r'\]\(([^)]+)\)',source(f)):
            p=REPORT/dest.split('#')[0]
            assert p.is_file(),(f,dest)
            urls.add(p.resolve())
    assert re.findall(r'^(\d+)\. \*\*',source('REVISION.md'),re.M)==list('123456789')
    for k in ('REPORT','VERIFY','REVISION'):
        assert 'UNIT_R.md' in source(k+'.md')
    print('Проверено документов',len(files),'ссылок на разные файлы',len(urls),'записей',9)


if __name__=='__main__':
    links=pages()
    tests=0
    numbers()
    final()
