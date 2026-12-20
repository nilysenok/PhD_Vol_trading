"""Generate or check the round-by-round supplement entirely from published aggregates."""
from pathlib import Path
import json
import re
import sys
import pandas as pd

HERE=Path(__file__).resolve().parent
K=['round','block','h']
EPS=1e-12
WAVES=range(1,6)
ALTS=[
    'Сверить потери случайных назначений с потерями их физической смеси, прежде чем учить адресата.',
    'Вместо удлинения памяти оценивать время появления новой информации на проверенных часах.',
    'Разделить прямую реакцию на расхождение опор и её взаимодействие с личной уязвимостью.',
    'Вместо свободной константы проверять только поправку, исчезающую при согласии опор.',
    'Оценивать профиль при неизменной шкале и отдельно шкалу при неизменном профиле.',
    'Проверять изменение компетентности по уже созревшим исходам одной даты раздельно по составляющим.',
    'Отделить вес источника от скорости перехода между состояниями.',
    'Сравнить общий шок с независимо датированным внешним предиктором на сопоставимом календаре.'
]


def file(w,kind):
    return HERE/f'results{w}/{kind}'


def read(name):
    return pd.concat([pd.read_csv(file(w,name+'.csv'),float_precision='round_trip') for w in WAVES],
                     ignore_index=True)


def annual(l):
    a=l[~l.block.str.contains('Q')].copy()
    a.block=a.block.astype(int)
    return a


def data():
    a=annual(read('ledger'))
    d=read('diagnostics')
    g=read('decision')
    a=a.merge(d.drop(columns='delta'),on=K+['branch'],validate='one_to_one')
    a=a.merge(g.drop(columns='breadth'),on=['round','branch','h'],validate='one_to_one')
    stress=pd.read_csv(HERE/'stress.csv')
    for base,new in [('L_J','delta'),('XP','vs_xp')]:
        u=stress[stress.base==base]
        u=u.set_index(K).sort_index()
        assert len(u)==1500
        assert (u.delta-a.set_index(K)[new]).abs().max()<1e-11
        if base=='XP':
            a=a.merge(u[['rest5','rest3_names','names']].add_suffix('_xp'),on=K,validate='one_to_one')
    a=a.sort_values(K).reset_index(drop=True)
    assert a.passed.sum()==0 and len(a)==1500
    anchors=annual(pd.read_csv(HERE.parent/'series_844_883/results/ledger.csv'))
    all_delta=pd.concat([anchors,a]).pivot(index='round',columns=['block','h'],values='delta')
    return a,all_delta.sort_index(axis=1)


def fmt(v):
    if abs(v)<EPS:
        return '0'
    return (f'{v:+.6f}' if abs(v)>=5e-7 else f'{v:+.2e}').replace('.',',')


def both(d,keys):
    s=d.groupby('h')[keys].max().max(axis=1)
    return ', '.join('h'+str(i) for i in s[s<-EPS].index) or 'нет'


def pair(n,control,wide):
    overrides={884:875,885:882,897:896,903:895,934:935,973:905,1084:1041}
    matches=[int(x) for x in re.findall(r'(?<!\d)\d{3,4}(?!\d)',control)]
    m=overrides.get(n,next((x for x in matches if x in wide.index and x!=n),None))
    if m is None:
        return 'Для численного сравнения с прежним механизмом нет отдельного номера в таблице 844–1133.'
    diff=wide.loc[n]-wide.loc[m]
    return (f'К {m} выигрышей {int((diff<-EPS).sum())}/6, совпадений {int((abs(diff)<=EPS).sum())}/6. '
            +'Разности по порядку строк '+',  '.join(fmt(v) for v in diff)+'.')


def entry(n,desc,control,t,wide):
    refs=['delta','vs_xp']
    robust=refs+['rest5','rest3_names','rest5_xp','rest3_names_xp']
    worst=t.loc[t.delta.idxmax()]
    best=t.loc[t.delta.idxmin()]
    text=[f'### {n}. {desc}','',control.rstrip('.')+'. '+pair(n,control,wide),'',
          '|Год|h|Δ L_J|Δ XP|Δ к лучшей|Уровень|Профиль|Верх|Цена|Дни|Бумаги|Без 5 / 3 к L_J|Без 5 / 3 к XP|Кварталы|',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for row in t.itertuples():
        vals=(row.delta,row.vs_xp,row.gap,row.level,row.profile,row.tail,row.false_cost)
        text.append(f'|{row.block}|{row.h}|'+'|'.join(map(fmt,vals))+
                    f'|{row.better_days}/{row.days}|{row.better_lj}/{row.names_xp}/{row.breadth}|'
                    f'{fmt(row.rest5)} / {fmt(row.rest3_names)}|'
                    f'{fmt(row.rest5_xp)} / {fmt(row.rest3_names_xp)}|{row.quarters}/{row.total}|')
    cause='уровень' if worst.level>worst.profile else 'профиль'
    result='Обе опоры в двух годах — '+both(t,refs)+'. После четырёх раздельных проверок — '+both(t,robust)+'.'
    note=(f'Минимум Δ в {best.block} на h{best.h}. Максимум в {worst.block} на h{worst.h}, '
          f'там большее слагаемое даёт {cause}. '
          f'Крайние вклады дат {worst.best_day} ({fmt(worst.best_delta)}) и '
          f'{worst.worst_day} ({fmt(worst.worst_delta)}), имён — {worst.best_name} и {worst.worst_name}. '
          f'Изменено {100*worst.change_mass:.2f}% веса, потери выросли на {100*worst.false_mass:.2f}% веса.')
    return text+['',result+' '+note,'']


def group(t,wide,start,n):
    part=t[t['round'].between(start,n)]
    dd=wide.loc[start:n]
    count=(dd<-EPS).sum(axis=1)
    spread=dd.max()-dd.min()
    year,h=spread.idxmax()
    complement=((dd.min()<-EPS)&(dd.max()>EPS)).sum()
    return (f'{start}–{n}. Побед у L_J по номерам по порядку — '+', '.join(map(str,count))+
            f' из 6. В {complement} из 6 ячеек встречаются оба знака. Максимальный разброс '
            f'{fmt(spread.max())} в {year} на h{h}. Годовых прохождений с RMSE и MAE '
            f'{int(part.win.sum())}/{len(part)}. Полных допусков {int(part.passed.sum())}.')


def write(name,lines):
    path=HERE/name
    body='\n'.join(lines).rstrip()+'\n'
    if sys.argv[1:]==['--write']:
        with path.open('x') as out:
            out.write(body)
    else:
        assert path.read_text()==body,name


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use ordinary Python without -O')
    t,wide=data()
    digests=set()
    shared=['[Методика](PLAN.md) · [Чувствительность](STRESS.md) · [Итог](README.md)','',
            'Минус лучше. Три счётчика бумаг — лучше L_J, XP, всех 25. Дни, уровень, профиль и верх '
            '(Y/L_J>2) относятся к L_J. Цена — сумма ухудшений на изменённых строках против L_J. '
            'Остатки сохраняют знаменатель после вычитания вклада пяти лучших дат цели или трёх лучших '
            'бумаг относительно каждой опоры отдельно. Δ к лучшей относится к минимуму 25 по году. '
            'Парные разности сопоставляют годовые потери с указанным номером. Смена данных или механизма '
            'снижает доказательность парного сравнения. Все результаты описательные.','',
            'Для каждой тройки статус H152_P22 прежний, новых сравнений с ней нет. '
            'Пробелы 2019 по h1, h5, h22 равны 0,019264, 0,035629, 0,081451. Нужен также DM на h5 и h22. '
            'DEV не измеряет эти пробелы. Исходные прогнозы и метрики проверены независимо, обсуждение '
            'по номерам составлено после серии. Формулы внутри серии зафиксированы заранее.','']
    for w in WAVES:
        content=(HERE/f'CARDS{w}.md').read_text()
        cards={int(n):(desc,ctrl) for n,desc,ctrl in re.findall(r'^\|(\d{3,4})\|([^|]+)\|([^|]+)\|$',content,re.M)}
        lo=884+50*(w-1)
        assert sorted(cards)==list(range(lo,lo+50))
        locks=json.loads(file(w,'LOCK.json').read_text())
        index=[f'# Круги {lo}–{lo+49}. Результаты и сравнения','',
               f'[Обсуждение и источники](ANALYSIS{w}.md) · [План](CARDS{w}.md) · [Формулы](SPEC{w}.md)','']+shared
        for start in range(lo,lo+50,10):
            name=f'R{start}_{start+9}.md'
            index+=[f'## [Разбор {start}–{start+9}]({name})','',group(t,wide,start,start+9),'']
            a=t[t['round'].between(start,start+9)]
            med=a.groupby('block')[['level','profile','tail']].mean()
            for year,v in med.iterrows():
                index+=[f'{year}. Среднее по правилам и срокам для уровня, профиля, верхней группы '
                        +', '.join(map(fmt,v))+'.','']
            lines=[f'# Круги {start}–{start+9}','',
                   f'[Сводка серии](ROUND{w}.md) · [Объяснения и статьи](ANALYSIS{w}.md)','']+shared
            for n in range(start,start+10):
                digests.add(tuple(locks[k]['forecasts'][str(n)] for k in sorted(locks)))
                lines+=entry(n,*cards[n],t[t['round']==n],wide)
                if (n-883)%3==0:
                    index+=[group(t,wide,n-2,n),'']
                if (n-883)%30==0:
                    index+=['**Ревизия 30.** '+group(t,wide,n-29,n)+' '+ALTS[(n-883)//30-1],'']
            write(name,lines)
        if w==5:
            index+=['Остаток последней тройки. '+group(t,wide,1133,1133),'']
        write(f'ROUND{w}.md',index)
    print('PASS 250 round reviews, 1500 rows, distinct forecast sequences',len(digests))
    for h,v in t.groupby('h'):
        keys=['delta','vs_xp','rest5','rest3_names','rest5_xp','rest3_names_xp']
        flags=v.groupby('round')[keys].max()<-EPS
        print('h',h,'both anchors',flags.iloc[:,:2].all(axis=1).sum(),
              'robust to L_J',flags.iloc[:,:4].all(axis=1).sum(),
              'robust to both',flags.index[flags.all(axis=1)].tolist())


if __name__=='__main__':
    main()
