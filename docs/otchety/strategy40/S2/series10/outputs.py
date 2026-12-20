"""Publish outcomes for every registered ID, including empty and failed comparisons."""
import csv
from io import StringIO
import json
from k12dev import TEMP,sha
from publish_s2 import table
from .publication import publish
from .access import LOG,FOLDER,completed
from .listings import rows,sheet,BANDS419 as BANDS


def result(s,env,key,metric):
    scenario=s[env]
    e=scenario['extra']
    if metric in ('index','net'):
        return e[key]['market' if metric=='index' else 'daily']
    if metric in BANDS:
        v=e['A' if key=='T_t' else 'L']['bands'][metric]
        return [v['net'][i] if v['n'][i] else None for i in range(2)]
    if metric=='difference':
        return e[key[0]]['vs_'+key[1]]['daily']
    if metric in ('term','debit'):
        return e[key[0]]['vs_'+key[1]]['scaled' if metric=='debit' else 'term']
    if metric=='exposure':
        return e[key[0]]['exposure']
    if metric in ('own_common','over_leader'):
        x=e[key[0]]
        return [v if t[1]>0 else None for t,v in zip(x['observed'],x[metric])]
    if metric in ('minus3','minus3stock'):
        field={('minus3',1):'minus3',('minus3',2):'minus3delta',
               ('minus3stock',1):'cut',('minus3stock',2):'delta_cut'}
        return e[key[0]][field[metric,len(key)]]
    assert metric in ('block10','block42')
    return e[key[0]]['vs_'+key[1]]['daily']


def outcomes(n,pre,summary,ids):
    output=StringIO()
    w=csv.writer(output,lineterminator='\n')
    w.writerow(['id','attempt','before_2019','since_2019','joint_sign','p_raw','p_upper','family'])
    for uid,(role,env,label,m,fam) in rows(n).items():
        raw=None
        upper=1.
        if role=='screen':
            key=env.split('_')[0]
            prefix='common_' if '_' in env else ''
            tests=pre['comparisons'][key]
            stats=[tests.get(prefix+part) for part in ('pre','post')]
            values=[a[label][m] if a else None for a in stats]
        else:
            values=result(summary['scenarios'],env,label,m)
            if fam=='primary' or m.startswith('block'):
                t=summary['scenarios'][env]['tests'][label[0]]
                length='21' if fam=='primary' else m[5:]
                raw=t['blocks'][length]['p']
                upper=raw if t['powered'] else 1.
        sign='incomplete' if None in values else 'positive' if min(values)>0 else 'failed'
        w.writerow([uid,ids[role],*values,sign,raw,upper,fam])
    return output.getvalue()


def pair(values):
    return ' / '.join(f'{v:+.2f}' if v is not None else 'нет' for v in values)


def appendix(n,pre,summary,screen_id,delta,distribution):
    comparison=pre['comparisons']
    rows=[]
    for lag in ('t','late'):
        for split in ('pre','post','common_pre','common_post'):
            a=comparison[lag].get(split)
            if not a:
                continue
            for key in ('IX','JQ'):
                r=a[key]
                rows.append([lag,split,key,r['n'],f"{r['mse_gain']:+.3f}",r['orders_changed'],
                             r['fills_changed'],r['both'],pair([r['gross_delta'],r['fee_delta']]),
                             f"{r['net_delta']:+.2f}",r['joint_losses']])
    e=summary['scenarios']['base']['extra']
    lines=['## Добавка прогноза при неизменной предельной плате',
           f"Предварительный расчёт {screen_id}, {pre['count']} возможностей, {pre['filled']} исполнений T. "
           f"С полной книгой совпало {delta['matched']} покупок. Меняется количество на {delta['size']}, "
           f"статус исполнения на {delta['other']}, деньги T на {delta['change']:+.2f} ₽. "
           "Обучение только по завершённым дням. В t исходное поступление, в late предыдущее. "
           "Части pre до 2019 и post с 2019. В common только доступные в обе поставки без нового обучения. "
           "IX и JQ измеряют остаток после линейной и квадратичной модели. Положительное число ошибки "
           "означает снижение средней квадратичной ошибки, единица б.п.². Все денежные величины прогноза "
           "в б.п. фактического дебета на каждой возможности, суммарно по назначениям.",
           table(['Срок','Часть','Пара','N','Выигрыш в ошибке','Δ приказов','Δ покупок','Общие',
                  'Δ до платы / Δ платы','Δ чистая','Общие убытки'],rows),
           '## Состояние двух лидеров и исходная книга по каждой части',
           'В таблице суммы до 2019 / с 2019, ₽ по дате покупки. Условия и исключения по карточке. '
           'Для A и B приведена сумма покупок T, от которых отказались. Для C приведено изменение '
           'денег при прежнем количестве и новой дате продажи.',
           table(['Поставка','Состояние','Назначения','Куплено T','T, ₽','Снято A, ₽','Снято B, ₽','Срок C, ₽'],
                 [[name,band,*[' / '.join(map(str,g[field])) for field in ('n','eligible')],pair(g['net']),
                   pair(g['missed']),pair(e[b]['bands'][band]['missed']),pair(e[c]['bands'][band]['term'])]
                  for name,a,b,c in [('t','A','B','C'),('late','L','M','N')] for band in BANDS
                  for g in [e[a]['bands'][band]]]),
           '## Сдвиг приказа покупки на один полный бар',
           'Каждый слот сдвинут с h на h+1. Разложение late минус base в ₽. Цена на меньшем '
           'количестве включает плату. Добавленные учитываются со своим знаком, упущенные вычитаются.',
           table(['Книга','Общие','Другая цена','Отказ по защите до / после','Цена','Размер',
                  'Добавлено / пропущено','Суммы новых / упущенных','Разность'],
                 [[k,v['both'],v['changed'],f"{v['base_guard']} / {v['late_guard']}",
                   f"{v['price']:+.2f}",f"{v['size']:+.2f}",f"{v['new']} / {v['lost']}",
                   pair([v['added'],v['missed']]),f"{v['delta']:+.2f}"] for k,v in sorted(delta['lag'].items())]),
           '## Совпадение риска',
           'Разные обновления и решения посчитаны по дате факта. Когда две книги одновременно '
           'теряют на одной бумаге в один финансовый день, общая потеря равна меньшему убытку. '
           'Условное выравнивание загрузки проводится отдельно по каждой части. Порядок чисел тот же.',
           table(['Книга','Обновления','С изменением','Общие дни-бумаги','Потери, ₽','Из них общие, ₽',
                  'После индекса на меньшем дебете, ₽','При равной загрузке, ₽'],
                 [[k,*[' / '.join(map(str,e[k][label])) for label in ('updates','switches')],e[k]['active_both'],
                   *[pair(e[k][label]) for label in ('loss','joint_loss','comparison','exposure')]] for k in 'ABC']),
           f"Для каждого из {len(distribution.splitlines())-1} [идентификаторов](VIEWS{n}.csv) "
           f"сохранён [исход](OUTCOMES{n}.csv). Для несопоставимых вероятностей применяется единица. "
           "Условная дата сообщения не устанавливает даты фактической доставки. BI03 также условна."]
    lines.append(table(['Книга','Полное состояние / с ценами l до 2019','То же с 2019',
                        'Собственный вклад, ₽','Сверх движения l, ₽'],
                       [[k,*[' / '.join(map(str,row)) for row in e[k]['observed']],
                         pair(e[k]['own_common']),pair(e[k]['over_leader'])] for k in 'ABC']))
    return '\n\n'.join(lines)


def publish_checked(n,name,audit,note):
    run,done=completed(LOG,n,'run',name)
    check,checked=completed(LOG,n,'audit',audit)
    origin=run['prior']['screen']['id']
    screen,pre=completed(LOG,n,'screen',origin)
    assert check['prior']['run']['id']==name and check['prior']['screen']==run['prior']['screen']
    for start,finish in ((screen,pre),(run,done),(check,checked)):
        assert start['views']==len(rows(n)) and start['code'][f'VIEWS{n}.csv']==sha(FOLDER/f'VIEWS{n}.csv')
        assert all(sha(TEMP/start['id']/path)==h for path,h in finish['output'].items())
    assert screen['code']==run['code']==check['code']
    assert sheet(n)==(FOLDER/f'VIEWS{n}.csv').read_text() and note.strip()
    s=json.loads((TEMP/origin/'screen.json').read_text())
    d=json.loads((TEMP/name/'summary.json').read_text())
    delta=json.loads((TEMP/name/'comparison.json').read_text())
    text=outcomes(n,s,d,dict(screen=origin,run=name))
    path=FOLDER/f'OUTCOMES{n}.csv'
    if path.exists():
        assert path.read_text()==text
    else:
        path.write_text(text)
    extra=appendix(n,s,d,origin,delta,text)
    note=note.strip()+'\n\n'+extra+f" SHA-256 исходов `{sha(path)}`."
    publish(name,audit,note,FOLDER,418)
