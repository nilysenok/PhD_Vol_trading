"""Re-enumerate the fixed family. No new family or trading search."""
from fractions import Fraction as Q
from decimal import Decimal as D
from audit06.aggregate import group
from audit07.panels import fmt,panel,render

PAIRS={'A':'AJ','B':'BY','C':'Q'}
YEARS=tuple(map(str,range(2015,2022)))
SCALE=10**12
N=21082


def difference(x,y):
    # The pre-specified rounding includes the binary64 subtraction and multiplication.
    return round((float(x)-float(y))*SCALE)


def minimum(terms,dates,mask,size):
    assert len(terms)==len(dates)==7 and min(dates)>0
    assert size in (128,16) and 0<=mask<size
    stride=1 if size==128 else 2
    signed=[(-v if (mask>>(i//stride))&1 else v) for i,v in enumerate(terms)]
    return min(Q(sum(signed[:4]),sum(dates[:4])),Q(sum(signed[4:]),sum(dates[4:])))


def infer(terms,dates,size):
    assert set(terms)==set(PAIRS)
    rows=[{a:minimum(terms[a],dates,i,size) for a in PAIRS} for i in range(size)]
    result={}
    for a,v in rows[0].items():
        own=sum(r[a]>=v for r in rows)
        top=sum(max(r.values())>=v for r in rows)
        assert 1<=own<=top<=size
        result[a]=dict(n=own,nmax=top,observed=float(v/SCALE),
                       raw=Q(own,size),maxT=Q(top,size),search=Q(min(size,N*own),size))
    running=0
    for i,a in enumerate(sorted(PAIRS,key=lambda k:(result[k]['n'],k))):
        running=min(size,max(running,(3-i)*result[a]['n']))
        result[a]['holm']=Q(running,size)
        assert result[a]['search']==1
    return rows,result


def reconstruct(slices):
    dates=[slices['A','year',y]['dates'] for y in YEARS]
    terms={}
    for a,b in PAIRS.items():
        for k in (a,b):
            assert [slices[k,'year',y]['dates'] for y in YEARS]==dates
        terms[a]=[difference(slices[a,'year',y]['net'],slices[b,'year',y]['net']) for y in YEARS]
    return dates,terms


def report(t):
    days,terms=reconstruct(group(t['slices'],'book group label'))
    out=['# С5‑07. Перебор знаков годовых разностей','',
         '[Разбор](REPORT.md) · [Формула](UNITS.md) · [Повторный расчёт](../narrative07/masks.py)','',
         'Исходная семья A−AJ, B−BY и C−Q. В таблице по годам показаны разности net в долях, '
         'умноженные на 10¹² с округлением к ближайшему целому. Каждая строка задаёт общий знак '
         'для всех трёх разностей. При блоках сначала суммируются округлённые числа.']
    panel(out,'Год Даты A−AJ B−BY C−Q',[[y,days[i],*[terms[k][i] for k in PAIRS]]
                                     for i,y in enumerate(YEARS)])
    out+=['В каждой маске берётся меньший из двух средних приростов net на финансовую дату '
          'в частях 2015–2018 и 2019–2021. Равенство входит в оба счётчика. n сравнивает '
          'с собственной статистикой, nmax — с максимумом трёх. Делитель L равен размеру сетки. '
          'Порог проверяется до десятичной печати.']
    fixed=group(t['adjustment'],'book masks')
    raw=group(t['maxT'],'book masks')
    assert set(fixed)==set(raw)=={(k,size) for k in PAIRS for size in (128,16)}
    tests=[]
    detail=[]
    for size in (128,16):
        rows,result=infer(terms,days,size)
        for k,item in result.items():
            f,r=fixed[k,size],raw[k,size]
            assert f['N']==r['attempts']==N and 2**(f['binary']-1)<20*N<=2**f['binary']
            for field in ('n','nmax','holm'):
                assert f[field]==r[field]==item[field]
            for field in ('raw','maxT','search'):
                assert f[field]==item[field]
            assert r['guard']==item['search']
            assert r['observed']==f['observed'] and abs(D(f['observed'])-D(item['observed']))<D('2e-12')
            tests.append([size,k,fmt(item['observed']*10000,7),item['n'],item['nmax'],
                          *[fmt(item[f],7) for f in ('raw','maxT','holm','search')]])
        for i,row in enumerate(rows):
            bits=''.join('−' if i>>j&1 else '+' for j in range(7 if size==128 else 4))
            peak=max(row.values())
            vals=[*[row[a] for a in PAIRS],peak]
            detail.append([size,i,bits,*[fmt(Q(z*10000,SCALE),8) for z in vals],
                           ''.join(k for k in PAIRS if row[k]==peak)])
    panel(out,'L Метка Набл_б.п. n nmax n/L maxT Холм Поиск',tests)
    out+=['Чувствительность к накопленному поиску min(1, 21 082·n/L) равна единице '
          'даже при единственном совпадении. Это свойство разрешения сетки.','',
          'Ниже приведены средние в б.п. на дату. Знаки слева направо соответствуют годам '
          'либо блокам 2015–16, 2017–18, 2019–20 и 2021. Перечислены все равные максимумы.']
    panel(out,'L № Знаки A−AJ B−BY C−Q Максимум Метки',detail)
    return render(out)
