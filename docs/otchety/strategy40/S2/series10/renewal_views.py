"""All added support diagnostics included as separate comparisons."""
import csv
import sys
import io
from io import StringIO
from publish_s2 import table
from .study import module, requests as initial
from .register import result as existing


def requests(n):
    for role,condition,key,m in initial(n):
        yield role,condition,key,m
        if role=='screen':
            lag,*extra=condition.split('_')
            yield role,'_'.join([lag,'deep',*extra]),key,m


    for k in 'ABC':
        for name in module(n).EXCLUDE:
            yield 'run','base',k,name
            yield 'run','base',k+'T',name


def rows(n):
    result={}
    pairs=[k+r for k,r,_ in module(n).PAIRS]
    for role,condition,key,measure in requests(n):
        uid='.'.join(('S2','10',str(n),'v1',role,condition,key,measure))
        assert uid not in result
        primary=(role=='run' and condition=='base' and key in pairs and measure=='difference')
        result[uid]=(role,condition,key,measure,'primary' if primary else 'additional')
    assert sum(v[-1]=='primary' for v in result.values())==3
    return result


def sheet(n):
    s=io.StringIO()
    w=csv.writer(s,lineterminator='\n')
    w.writerow(['id','role','environment','target','metric','family'])
    for k,r in rows(n).items():
        w.writerow([k,*r])
    return s.getvalue()


def result(s,env,key,metric,rule):
    if metric in rule.EXCLUDE:
        return s[env]['extra'][key[0]]['omit' if len(key)==1 else 'omit_delta'][metric]
    if metric.endswith('_gap'):
        return s[env]['extra'][key[0]][metric]
    if metric in ('carry','cross'):
        return s[env]['extra'][key[0]][metric]
    if metric=='risk':
        t=s[env]['extra'][key[0]]
        return [v if n else None for v,n in zip(t[metric],t['valid_count'])]
    return existing(s,env,key,metric,rule)


def outcomes(n,pre,summary,ids):
    output=StringIO()
    w=csv.writer(output,lineterminator='\n')
    w.writerow(['id','attempt','before_2019','since_2019','joint_sign','p_raw','p_upper','family'])
    for uid,(role,env,label,m,fam) in rows(n).items():
        raw=None
        upper=1.
        if role=='screen':
            key=env.split('_')[0]
            prefix=('deep_' if '_deep' in env else '')+('common_' if '_common' in env else '')
            tests=pre['comparisons'][key]
            stats=[tests.get(prefix+part) for part in ('pre','post')]
            values=[a[label][m] if a else None for a in stats]
        else:
            values=result(summary['scenarios'],env,label,m,module(n))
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
        for split in ('pre','post','common_pre','common_post',
                      'deep_pre','deep_post','deep_common_pre','deep_common_post'):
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
           f"Предварительный расчёт {screen_id}, {pre['count']} назначений, {pre['filled']} исполнений T, {pre['renewals']} решений о продлении. "
           f"С полной книгой совпало {delta['matched']} покупок. Меняется количество на {delta['size']}, "
           f"статус исполнения на {delta['other']}, деньги T на {delta['change']:+.2f} ₽. "
           "Обучение только по завершённым дням. В обучении исключён текущий выпуск обеих подач. В t исходное поступление, в late предыдущее. "
           "Части pre до 2019 и post с 2019. В common только доступные в обе поставки без нового обучения. "
           "В deep для прежних прогнозов в обеих поставках уже было по 180 наблюдений на 80 датах или больше. "
           "IX и JQ измеряют остаток после линейной и квадратичной модели. Положительное число ошибки "
           "означает снижение средней квадратичной ошибки, единица б.п.². Все денежные величины прогноза "
           "в б.п. исходного дебета в каждой позиции, суммарно по решениям о продлении. В прогнозной части отклик уже чистый, добавочная плата ноль.",
           table(['Срок','Часть','Пара','N','Выигрыш в ошибке','Δ приказов','Δ продлений','Общие',
                  'Δ до платы / Δ платы','Δ чистая','Общие убытки'],rows),
           '## Доступные состояния в каждой части',
           'В таблице приведены количества и суммы до 2019 / с 2019 в рублях по дате исходной покупки '
           'на двух сроках поступления. Подробные определения в карточке.',
           table(['Срок','Условие','Назначения','Куплено T','T, ₽','A или L, ₽','B или M, ₽','C или N, ₽'],
                 [[name,band,*[' / '.join(map(str,g[field])) for field in ('n','eligible')],pair(g['net']),
                   pair(g['own']),pair(e[b]['bands'][band]['own']),pair(e[c]['bands'][band]['own'])]
                  for name,a,b,c in [('t','A','B','C'),('late','L','M','N')] for band in module(n).BANDS
                  for g in [e[a]['bands'][band]]]),
           '## Сдвиг приказа покупки на один полный бар',
           'Только покупка сдвинута с h на h+1. Утром час продажи прежний. Разложение late минус base в ₽. Цена на меньшем '
           'количестве включает плату. Добавленные учитываются со своим знаком, упущенные вычитаются.',
           table(['Книга','Общие','Другая цена','Отказ по защите до / после','Цена','Размер',
                  'Добавлено / пропущено','Суммы новых / упущенных','Разность'],
                 [[k,v['both'],v['changed'],f"{v['base_guard']} / {v['late_guard']}",
                   f"{v['price']:+.2f}",f"{v['size']:+.2f}",f"{v['new']} / {v['lost']}",
                   pair([v['added'],v['missed']]),f"{v['delta']:+.2f}"] for k,v in sorted(delta['lag'].items())]),
           '## Совпадение риска',
           'Обновления и изменения решений посчитаны по разным объявлениям. Когда две книги одновременно '
           'теряют на одной бумаге в один финансовый день, общая потеря равна меньшему убытку. '
           'Условное выравнивание загрузки проводится отдельно по каждой части. Порядок чисел тот же.',
           table(['Книга','Обновления','С изменением','Общие дни-бумаги','Потери, ₽','Из них общие, ₽',
                  'После индекса на меньшем дебете, ₽','При равной загрузке, ₽'],
                 [[k,*[' / '.join(map(str,e[k][label])) for label in ('updates','switches')],e[k]['active_both'],
                   *[pair(e[k][label]) for label in ('loss','joint_loss','comparison','exposure')]] for k in 'ABC']),
           f"Для каждого из {len(distribution.splitlines())-1} [идентификаторов](VIEWS{n}.csv) "
           f"сохранён [исход](OUTCOMES{n}.csv). Для несопоставимых вероятностей применяется единица. "
           "Условная дата сообщения не устанавливает даты фактической доставки. BI03 также условна."]
    return '\n\n'.join(lines)


if __name__=='__main__':
    print(sheet(int(sys.argv[1])),end='')
