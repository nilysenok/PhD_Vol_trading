"""Generate paired, per-rule and comparative results from the released tables."""
import json
from pathlib import Path
import sys
import pandas as pd
from ..waves_884.review import fmt, both, group

HERE=Path(__file__).resolve().parent
K=['round','block','h']
EPS=1e-12
IDEAS=[
    'Комбинация двух весов отделит предшествующий профиль от оценённого сдвига.',
    'Проверить нулевую личную часть сдвига против нулевого среднего.',
    'Сопоставить достижимую в реальном времени калибровку масштаба и исходный знак.',
    'Использовать отдельные часы появления фактов каждой бумаги и донора.',
    'Сопоставить общий шок с прогнозом до его появления, учитывая число разных дат.',
    'Сравнить общий уровень с опорой, из которой исключён сам получатель.',
    'Отделить датировку и качество измерения совместного движения от амплитуды.',
    'Проверить вклад добавленной информации и свежей шкалы порознь до нового запуска.',
    'Сравнить синхронное движение с личной асимметрией, затем с контрольным сдвигом часов.',
    'Проверить остаток прогнозной ошибки после удаления личной активности из рыночного сигнала.',
    'Сопоставить достигнутое снижение потерь с геометрически доступным запасом расширенного диапазона.',
    'Оценить границу при двух разных утренних сигналах и отделить уровень от распределения весов.',
    'Проверить, действительно ли сигнал основан на асимметрии, сопоставив с одинаковой для двух направлений дисперсией.',
    'Сопоставить результаты с общим и индивидуальным постоянным членом при одном источнике и на одной истории.',
    'Проверить вклад адресации личных уровней и их общего сдвига раздельно.',
    'Проверить цену запрета общего сдвига в каждой ветви и сопоставить с результатом без свободных уровней.'
]


def data(waves):
    def read(name):
        return pd.concat([pd.read_csv(HERE/f'results{w}/{name}.csv',float_precision='round_trip')
                          for w in waves],ignore_index=True)
    l=read('ledger')
    a=l[~l.block.str.contains('Q')].copy()
    a.block=a.block.astype(int)
    a=a.merge(read('diagnostics').drop(columns='delta'),on=K+['branch'],validate='one_to_one')
    a=a.merge(read('decision').drop(columns='breadth'),on=['round','branch','h'],validate='one_to_one')
    stress=read('stress')
    u=stress[stress.base=='XP'].set_index(K)
    a=a.merge(u[['rest5','rest3_names','names']].add_suffix('_xp'),on=K,validate='one_to_one')
    a=a.sort_values(K).reset_index(drop=True)
    wide=a.pivot(index='round',columns=['block','h'],values='loss').sort_index(axis=1)
    orig=pd.read_csv(HERE.parent/'deep_842/data_polish2/ledger.csv')
    orig=orig[~orig.block.str.contains('Q')].copy()
    orig.block=orig.block.astype(int)
    ref=orig.pivot(index='rule',columns=['block','h'],values='loss').sort_index(axis=1)
    assert len(a)==len(waves)*300 and (a.groupby('round').size()==6).all()
    return a,wide,ref


def pair(n,w,lines,t,wide,ref):
    cols=lines[n]
    if w==1:
        title,alternative=cols
        parent=['DYN842_J','L_J','XP',n-30,n-10][(n-1134)//10]
    else:
        anchor,hyp,alternative=cols
        title=anchor+'. '+hyp
        parent=(anchor if n<1194 else 1184+(n-1184)%10) if w==2 else (1214 if w==3 else 1274)+(n-1234)%10
    if w==7:
        parent=1281
    if w==8:
        parent=1434+(n-1484)%25
    if w==9:
        parent=1434+(n-1534)%25
    if w==10:
        parent=1434+(n-1584)%25 if (n-1584)%25 not in (13,14) else anchor
    key=ref if isinstance(parent,str) else wide
    delta=wide.loc[n]-key.loc[parent]
    result=(f'К {parent} побед {int((delta<-EPS).sum())} из 6, совпадений {int((abs(delta)<=EPS).sum())}. '
            +'По порядку таблицы '+', '.join(map(fmt,delta))+'.')
    text=[f'### {n}. {title}','','Парная проверка — '+alternative+'. '+result,'',
          '|Год|h|Δ L_J|Δ XP|Δ к лучшему|Уровень|Профиль|Верх|Цена|Дни|Бумаги|Без 5 / 3 к L_J|Без 5 / 3 к XP|Кварталы|',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for row in t.itertuples():
        vals=(row.delta,row.vs_xp,row.gap,row.level,row.profile,row.tail,row.false_cost)
        text.append(f'|{row.block}|{row.h}|'+'|'.join(map(fmt,vals))+
                    f'|{row.better_days}/{row.days}|{row.better_lj}/{row.names_xp}/{row.breadth}|'
                    f'{fmt(row.rest5)} / {fmt(row.rest3_names)}|'
                    f'{fmt(row.rest5_xp)} / {fmt(row.rest3_names_xp)}|{row.quarters}/{row.total}|')
    keys=['delta','vs_xp']
    stress=keys+['rest5','rest3_names','rest5_xp','rest3_names_xp']
    worst=t.loc[t.delta.idxmax()]
    best=t.loc[t.delta.idxmin()]
    main='уровень' if worst.level>worst.profile else 'профиль'
    note=(f'Обе опоры в двух годах — {both(t,keys)}. После раздельных исключений — {both(t,stress)}. '
          f'Лучшая Δ к L_J в {best.block} на h{best.h}, слабейшая в {worst.block} на h{worst.h}, '
          f'там большее слагаемое даёт {main}. В этом блоке крайние вклады целевых дат '
          f'{worst.best_day} ({fmt(worst.best_delta)}) и {worst.worst_day} ({fmt(worst.worst_delta)}), '
          f'имён — {worst.best_name} и {worst.worst_name}. Изменено {100*worst.change_mass:.2f}% веса, '
          f'потери увеличились на {100*worst.false_mass:.2f}% веса. '
          f'Побед по годовому QLIKE над контролями {t.q_ok.sum()}, с RMSE, MAE и активностью '
          f'{t.win.sum()}, с охватом и кварталами {t.passed.sum()}.')
    return text+['',note,'']


def write(name,lines):
    path=HERE/name
    body='\n'.join(lines).rstrip()+'\n'
    if sys.argv[1:]==['--write'] and not path.exists():
        with path.open('x') as out:
            out.write(body)
    assert path.read_text()==body,name


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use ordinary Python without -O')
    waves=range(1,1+len(list(HERE.glob('results[0-9]*/RECEIPT.json'))))
    t,wide,ref=data(waves)
    delta=wide-ref.loc['L_J']
    shared=['[Методика](PLAN.md) · [Сводка и ограничения](README.md)','',
            'Все Δ в QLIKE. Меньше нуля лучше. Лучший контроль определяется по году из 25. '
            'Уровень, профиль, верхняя группа y>2 L_J и цена всех ухудшений к L_J. Дни с выигрышем '
            'у L_J и всего. Бумаги с выигрышем у L_J, XP и всех 25. Остатки без пяти дат или трёх '
            'бумаг рассчитаны раздельно, исходный знаменатель сохраняется. Кварталы совмещают QLIKE, '
            'RMSE, MAE и активность. Разложение известно только после исхода. Сопоставление кандидатов '
            'выполнено по итогам заранее зарегистрированного пакета.','',
            'На каждой тройке H152_P22 сохранён. Прямого раннего сравнения с ним нет. '
            'Нужны снижения QLIKE 2019 на 0,019264, 0,035629, 0,081451 и DM на h5 и h22. '
            'Нового внешнего источника нет. Два расчёта на данных разработки проверены.','']
    ids=set()
    for w in waves:
        file='CARDS'+('' if w==1 else str(w))+'.md'
        spec='ESTIMATE.md' if w==1 else 'PLAN1534.md' if w==9 else f'SPEC{w}.md'
        cards=[line.strip('|').split('|') for line in (HERE/file).read_text().splitlines() if line.startswith('|1')]
        cards={int(n):rest for n,*rest in cards}
        lo=1134+50*(w-1)
        assert sorted(cards)==list(range(lo,lo+50))
        locks=json.loads((HERE/f'results{w}/LOCK.json').read_text())
        index=[f'# Круги {lo}–{lo+49}. Результаты и сравнения','',
               f'[Обсуждение и источники](ANALYSIS{w}.md) · [Карточки]({file}) · [Формулы]({spec})','']+shared
        for start in range(lo,lo+50,10):
            name=f'R{start}_{start+9}.md'
            index+=[f'## [Разбор {start}–{start+9}]({name})','',group(t,delta,start,start+9),'']
            lines=[f'# Круги {start}–{start+9}','',
                   f'[Сводка серии](ROUND{w}.md) · [Выводы и статьи](ANALYSIS{w}.md)','']+shared
            for n in range(start,start+10):
                ids.add(tuple(locks[k]['forecasts'][str(n)] for k in sorted(locks)))
                lines+=pair(n,w,cards,t[t['round']==n],wide,ref)
                if (n-1133)%3==0:
                    index+=[group(t,delta,n-2,n),'']
                if (n-1133)%30==0:
                    index+=['**Ревизия 30.** '+group(t,delta,n-29,n)+' '+IDEAS[(n-1133)//30-1],'']
            write(name,lines)
        if w==7:
            index+=['Остаток тройки. '+group(t,delta,1482,1483),'']
        if w==8:
            index+=['Остаток тройки. '+group(t,delta,1533,1533),'']
        if w==10:
            index+=['Остаток тройки. '+group(t,delta,1632,1633),'']
        write(f'ROUND{w}.md',index)
    print('PASS reviews',len(wide),'rows',len(t),'distinct',len(ids))
    for h,v in t.groupby('h'):
        keys=['delta','vs_xp','rest5','rest3_names','rest5_xp','rest3_names_xp']
        flags=v.groupby('round')[keys].max()<-EPS
        print('h',h,'both anchors',flags.iloc[:,:2].all(axis=1).sum(),
              'robust to both',flags.index[flags.all(axis=1)].tolist())


if __name__=='__main__':
    main()
