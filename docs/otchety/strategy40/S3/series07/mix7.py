"""Equal weights on disjoint capital. Compare signed net paths and common loss days."""
from pathlib import Path
import numpy as np
import sys
import tables7
from tables7 import table,HERE
from read4 import a
import json

FIELDS=['main_'+k for k in ('P','G','C','fills','held','rights')]+['gross','fee','rights']
PAIRS=('DG','EI','FJ')


def cells(record,select):
    dates=len(select)
    h=select.repeat(9)
    P,G,C=(record['main_'+key][-dates:][select] for key in 'PGC')
    held,fills=(record['main_'+k][-9*dates:][h] for k in ('held','fills'))
    rights=record['rights'][-9*dates:][h]
    if 'main_rights' in record:
        np.testing.assert_array_equal(rights,record['main_rights'][-9*dates:][h])
    np.testing.assert_array_equal(rights,rights[::9].repeat(9,axis=0))
    net=(G-C).sum(1)/17
    np.testing.assert_allclose(net,(record['gross']-record['fee'])[select],atol=1.e-12,rtol=0.)
    return dict(p=P.sum(1)/17,g=G.sum(1)/17,c=C.sum(1)/17,n=net,
          pos=held.reshape(-1,9,17),rule=rights.reshape(-1,9,17)[:,0],
          fills=fills.reshape(-1,9,17),P=P,G=G,C=C)


def diff(u,v):
    return np.logical_or.reduce([np.abs(u[k]-v[k])>1.e-12 for k in ('P','G','C')])


def overlap(u,v):
    return (np.count_nonzero(u['rule']!=v['rule']),
            np.count_nonzero(u['pos']!=v['pos']),
            np.count_nonzero(u['fills']!=v['fills']))


def summary(names,x,f,g,h,dates):
    mix={k:(f[k]+g[k])/2 for k in ('n','p','g','c','P','G','C')}
    np.testing.assert_allclose(mix['n'],mix['g']-mix['c'],atol=1e-12,rtol=0.)
    cap=min(x['p'].sum(),mix['p'].sum())
    raw=100*(x['n']-mix['n']).sum()
    equal=None if cap<=0 else 100*cap*(
        x['n'].sum()/x['p'].sum()-mix['n'].sum()/mix['p'].sum())
    keep=diff(x,mix)
    months=lambda mask:len(set(dates[mask.any(1)].astype('datetime64[M]')))
    money=[*names,round(mix['g'].sum()*100,6),round(mix['c'].sum()*100,6),
           round(mix['p'].sum(),6),round(mix['n'].sum()*100,6),
           round(raw,6),round(equal,6) if equal is not None else 'н/д',
           months(keep),keep.any(0).sum()]
    f1,g1=diff(f,h),diff(g,h)
    coincident=diff(x,f)&diff(x,g)
    cells=[*names,*overlap(f,g),*overlap(x,f),*overlap(x,g),*overlap(f,h),*overlap(g,h),
           (f1&g1).sum(),(f1&~g1).sum(),(g1&~f1).sum(),
           months(coincident),coincident.any(0).sum()]
    b,c=f['n']<0,g['n']<0
    joint=b&c
    worse=joint&(x['n']<=mix['n'])
    less=joint&(x['n']<0)&~worse
    zero=joint&(x['n']==0)
    above=joint&(x['n']>0)
    assert np.array_equal(joint.astype(int),worse.astype(int)+less+zero+above)
    loss=[*names,(b&~c).sum(),(c&~b).sum(),joint.sum(),worse.sum(),less.sum(),zero.sum(),above.sum(),
          round(100*(x['n']-mix['n'])[joint].sum(),6),
          round(100*(x['n']-mix['n'])[~joint].sum(),6)]
    return money,cells,loss


def build(n):
    assert 338<=n<=343
    start=json.loads((HERE/f'log{n}.jsonl').read_text().splitlines()[0])
    assert start['external']['previews'][-3:]==['mix_'+label for label in PAIRS]
    assert start['files']['mix7.py']==a.digest(Path(__file__).resolve())
    data=tables7.load(n,fields=FIELDS)
    dates=a.read_dates()
    totals=[]
    for h in ('h1','h2'):
        use=a.rubrics(dates)[h]
        for k,r in zip('ABC',PAIRS):
            totals.append(summary((k+'·'+r,h),*(cells(data[j],use) for j in k+r+'H'),dates[use]))
    money,counts,losses=map(list,zip(*totals))
    return '\n\n'.join(['## Две отдельные кассы',
        'Смесь пополам, каждая составляющая со своими решениями и платой. Разности полной идеи к смеси в п.п., загрузка в эквивалентных днях.',
        table(['Пара','Часть','Валовая','Плата','Загрузка','Чистая','Разность','На меньшей загрузке','Месяцы','Имена'],money),
        'U и V обозначают первый и второй частичные контроли, X полную идею. В каждой тройке указаны числа различий по правам на утро, занятым часам и исполнениям по именам. Последние пять столбцов по несовпадениям денег и загрузки на бумаге и дне. Для X к обоим считаются отличия от каждого одновременно.',
        table(['Пара','Часть',*[s+' '+k for s in ('UV','XU','XV','UH','VH') for k in ('П','Ч','И')],
               'Оба к H','Только U','Только V','Месяцев X к обоим','Имён'],counts),
        'По дням суммарного убытка обоих компонентов отдельно выделено уменьшение убытка при сохранении его знака. В колонке без улучшения также равенство с убытком смеси. Δ по тем же дневным деньгам, без выбора подгруппы.',
        table(['Пара','Часть','Только U','Только V','Оба','Без улучшения','Меньше','Ноль','Плюс',
               'Δ в общие','Δ в прочие'],losses)])


if __name__=='__main__':
    n=int(sys.argv[1])
    path=HERE/f'REPORT{n}.md'
    text=build(n)
    if '--write' in sys.argv:
        assert '## Две отдельные кассы' not in path.read_text()
        with path.open('a') as out:
            print('\n'+text,file=out)
    assert text in path.read_text()
    print(text)
