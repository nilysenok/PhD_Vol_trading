"""Generate cards before scoring. Input order is fixed and is independent of gap values."""
import sys
import pandas as pd
from .bank import HERE,N


def eligible(group):
    x=pd.read_csv(HERE/f'ceiling{group}.csv')
    assert len(x)==750 and set(x.h)=={1,5,22}
    ok=x.groupby(['family','id']).can.min()
    assert len(ok)==125
    for j in range(25):
        for f in range(5):
            if ok[f,25*f+j]:
                yield group,j,f


def save(name,raw):
    p=HERE/name
    if sys.argv[-1]=='--write':
        with p.open('x') as out:
            out.write(raw)
    assert p.read_text()==raw


def prepare(wave,groups):
    done=set()
    for k in range(1,wave):
        done.update(tuple(t[1:]) for t in pd.read_csv(HERE/f'cards{k}.csv').values.tolist())
    pool=[t for g in groups for t in eligible(g) if t not in done]
    print('Eligible',len(pool))
    assert len(pool)>=50
    start=1634+(wave-1)*50
    chosen=pool[:50]
    cards=pd.DataFrame([[start+i,*item] for i,item in enumerate(chosen)],columns=['round','group','j','f'])
    save(f'cards{wave}.csv',cards.to_csv(index=False))
    rows=[f'# Карточки {start}–{start+49}','','[Единая карточка и отказы](METHOD.md) · [Протокол](GATES.md)',
          '', 'Каждая строка задаёт три отдельные гипотезы по направлениям таблицы по ссылке. В столбцах '
          'верхняя граница квартальных побед в длинной ветви и нижняя из двух верхних границ широты по годам. '
          'Значения не используются как веса. Одна строка всегда одна процедура.','',
          '|Круг|Номер формулы f|Источник|h1|h5|h22|','|---|---|---|---|---|---|']
    for i,(g,j,f) in enumerate(chosen):
        x=pd.read_csv(HERE/f'ceiling{g}.csv')
        x=x[x.id==25*f+j]
        assert len(x)==6 and x.can.min()==1
        stats=[]
        for h in (1,5,22):
            y=x[x.h==h]
            stats.append(f'{y[y.branch=="T2019"].max_wins.iloc[0]}/12 · {y.breadth.min()}/17')
        rows.append(f'|{start+i}|[{g}.{f}](BOUND{g}.md)|{N[j]}|'+ '|'.join(stats)+'|')
    save(f'CARDS{wave}.md','\n'.join(rows)+'\n')


if __name__=='__main__':
    assert __debug__
    prepare(int(sys.argv[1]),[int(i) for i in sys.argv[2:] if i!='--write'])
