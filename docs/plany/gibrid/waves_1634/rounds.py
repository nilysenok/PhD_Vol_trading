"""Per-issue science log, 3/10/30 comparisons, joint robust summaries."""
import sys
import numpy as np
import pandas as pd
from .bank import HERE,N,OLD,read


def take(root,name):
    return pd.read_csv(root/(name+'.csv'),float_precision='round_trip',dtype={'block':str})


def generate(w):
    path=HERE/f'results{w}'
    start=1634+(w-1)*50
    l,d,s,t,g,p=(take(path,f) for f in ('ledger','diagnostics','stress','tasks','decision','progress'))
    c=take(HERE,f'cards{w}').set_index('round')
    k=take(OLD/'results3','ledger')
    j=take(OLD/'results7','ledger')
    parent=pd.concat([k[(k['round']==1281)&(k.h!=22)],j[(j['round']==1445)&(j.h==22)]])
    axes=['branch','block','h']
    key=['round']+axes
    vals=l.merge(parent[axes+['loss']].rename(columns={'loss':'base'}),on=axes,validate='many_to_one')
    vals['imp']=vals.loss-vals.base
    q=vals[vals.block.str.contains('Q')].copy()
    a=vals[~vals.block.str.contains('Q')].merge(g,on=['round','branch','h'],validate='one_to_one')
    a=a.merge(d.drop(columns=['breadth','delta']),on=key,validate='one_to_one')
    a['plateau']=a.breadth>=9
    a['annual']=a.win.astype(bool)&a.plateau
    mean=q.groupby(['round','branch','h']).agg(average=('loss','mean'),miss=('gap',lambda x:x.clip(lower=0).mean()))
    worst=q.loc[q.groupby(['round','branch','h']).gap.idxmax(),['round','branch','h','block','gap']]
    worst.columns=['round','branch','h','worst_q','worst_gap']
    a=a.merge(mean.reset_index(),on=['round','branch','h']).merge(worst,on=['round','branch','h'])
    for base in ('XP','L_J'):
        st=s[s.base==base].set_index(key)
        st=st.assign(ub=st[['max100_5','max100_22','max100_44']].max(1))
        a=a.merge(st[['ub']].rename(columns={'ub':'bound'+base}).reset_index(),on=key)
    assert len(a)==300
    coeff=read(path/'TRAIN.json')
    receipt=read(path/'RECEIPT.json')
    rows=[f'# Круги {start}–{start+49}', '',
        f'[Карты](CARDS{w}.md) · [Пересмотр](REVIEW{w}.md) · [Цепочка](results{w}/RECEIPT.json) · '
        f'[Обучение](results{w}/TRAIN.json) · [Имена](results{w}/tasks.csv) · [Стресс](results{w}/stress.csv)','',
        'Каждая строка — отдельный год разработки и срок. Разности равны потере номера минус потери сравнения. '
        'Плюс означает ухудшение. A — 1281 на h1 и h5, 1445 на h22. Лидер определяется по году среди 25. '
        'Широта учитывает личного лидера среди 25. Кварталы включают все пороги. Проверки года в порядке QLIKE, RMSE, MAE, активности. '
        'Знак + в этих четырёх позициях означает пройденный порог. Последняя пара — личный коэффициент по модулю в среднем по 51 ячейке и максимум.','',
        'Разложение уровень плюс профиль, сильное недопредсказание Y>2 L_J, выгодные и худшие дни и остатки относятся к L_J. '
        'В графе остатков из разности по отдельности вычтены пять лучших дней или три лучших имени без перенормировки. '
        'Верхние границы к XP и L_J — худшая из трёх длин блока с одновременной поправкой по 100 сравнениям внутри серии. '
        'Нет общей корректировки на все исторические исследования.','',
        f'Две реализации, максимум расхождения прогноза {receipt["max_pred"]:.3g}, коэффициента {receipt["max_coef"]:.3g}, '
        f'метрик {receipt["max_metric"]:.3g}. Счётчик {receipt["counter_before"]} → {receipt["counter_after"]}. '
        'H152_P22 не меняется. Недостающие снижения QLIKE 2019 для h1, h5, h22 — 0,019264, 0,035629, 0,081451. '
        'Не подтверждены DM на h5 и h22. Прямого раннего сопоставления с H152_P22 нет.','']
    return c,a,q,p,rows,coeff


def report(rows,c,a,q,coeff,n):
    t=a[a['round']==n].sort_values(['block','h'])
    g,j,f=c.loc[n].astype(int).tolist()
    rows+=[f'## {n} · {N[j]} · [формула {g}.{f}](BOUND{g}.md)','',
        '|Год·h|QLIKE|ΔA|Δлидер|Год|Имена|Кварталы|Средняя QLIKE кварталов|Средний проигрыш|Худший квартал и разрыв|Коэф.|',
        '|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|']
    for r in t.itertuples():
        marks=''.join('+' if x else '−' for x in (r.q_ok,r.rmse_ok,r.mae_ok,r.active>=9))
        weights=abs(np.asarray(coeff[f'{r.branch}_{r.block}_{r.h}'][str(n)]['coef'])[4:])
        rows.append(f'|{r.block}·{r.h}|{r.loss:.6f}|{r.imp:+.6f}|{r.gap:+.6f}|{marks}|{r.breadth}/17|'
                    f'{r.quarters}/{r.total}|{r.average:.6f}|{r.miss:.6f}|{r.worst_q} {r.worst_gap:+.6f}|'
                    f'{weights.mean():.3f} / {weights.max():.3f}|')
    rows+=['','|Год·h|Δ L_J|Уровень|Профиль|Хвост|Дни|Лучшая дата|Худшая дата|Остатки|Границы XP / L_J|',
           '|---|---:|---:|---:|---:|---:|---|---|---|---|']
    for r in t.itertuples():
        rows.append(f'|{r.block}·{r.h}|{r.delta:+.6f}|{r.level:+.6f}|{r.profile:+.6f}|{r.tail:+.6f}|'
                    f'{r.better_days}/{r.days}|{r.best_day} {r.best_delta:+.5f}|{r.worst_day} {r.worst_delta:+.5f}|'
                    f'{r.rest5:+.5f} / {r.rest3_names:+.5f}|{r.boundXP:+.5f} / {r.boundL_J:+.5f}|')
    v=t.loc[t.imp.idxmin()]
    z=t.loc[t.imp.idxmax()]
    outcome='уровня' if z.level>z.profile else 'профиля'
    dep=((t.delta<0)&(t.rest5>=0)).sum()
    signs=(t.groupby('h').imp.max()<-1e-12).sum()
    rows+=['',f'Лучший сдвиг к A в {v.block} на h{v.h} ({v.imp:+.6f}), худший в {z.block} на h{z.h} '
           f'({z.imp:+.6f}). Во второй ячейке выше вклад {outcome} к L_J. Выигрышей к L_J с потерей знака без пяти дат {dep} из '
           f'{int((t.delta<0).sum())}. Сроков с переносом к A {signs}/3. Не хватает квартальных побед в '
           f'{int((4*t.quarters<3*t.total).sum())}/6 проверок, широты в {int((t.breadth<9).sum())}/6.','']
    ideas=['изолировать отклик на известный предвестник до скачка','отделить разворот после пика от самого падения',
           'сравнить страховой уровень с текущим сдвигом всего рынка']
    names=['разделить рыночный вклад и девятое имя','проверить перенос без самооценки на получателе',
           'сравнить личный порог с общим при фиксированной массе изменений']
    memory=['сопоставить дискретное распознавание режима с непрерывной памятью','отделить состав участников от изменения их связи',
            'проверить обновление по уже созревшему более короткому сроку']
    first=t[t.h==1]
    fifth=t[t.h==5]
    last=t[t.h==22]
    a1=0 if (first.rest5>0).all() else 1 if (first["tail"]<0).all() else 2
    a5=0 if (fifth.profile>0).all() else 1 if (fifth.better_lj<9).any() else 2
    a22=0 if (last.worst_gap>.3).any() else 1 if (last.profile>0).all() else 2
    rows+=[f'Различающие проверки для следующего решения — на h1 {ideas[a1]}, '
           f'на h5 {names[a5]}, на h22 {memory[a22]}. '
           'Они допустимы только после сверки с выполненными формулами и границами.','']


def compare(rows,a,lo,hi):
    t=a[a['round'].between(lo,hi)]
    cross=t.groupby(['block','h']).imp.agg(['min','max'])
    count=int(((cross['min']< -1e-12)&(cross['max']>1e-12)).sum())
    spread=(cross['max']-cross['min'])
    year,h=spread.idxmax()
    rows+=[f'**{lo}–{hi}.** Разные знаки к A в {count}/6 ячеек. Наибольший разброс в {year} на h{h} '
           f'равен {spread.max():.6f}. Годовых прохождений с широтой {int(t.annual.sum())}/{len(t)}, '
           f'с одновременной экономией к XP и L_J по верхним границам {int(((t.boundXP<0)&(t.boundL_J<0)).sum())}. '
           'Разные знаки допускают взаимодополнение, но не дают способа выбора заранее.','']


def series(w):
    c,a,q,p,rows,coeff=generate(w)
    start=1634+(w-1)*50
    for n in range(start,start+50):
        report(rows,c,a,q,coeff,n)
        if (n-start+1)%3==0 or n==start+49:
            compare(rows,a,n-(n-start)%3,n)
        if (n-start+1)%10==0:
            rows+=[f'### Решение после {n}','']
            for r in p[p['first']==n-9].itertuples():
                rows+=[f'- h{r.h} · {r.quarters}/{r.possible} квартальных побед, средняя QLIKE {r.mean_loss:.6f}, '
                       f'средний положительный разрыв {r.miss:.6f}, пик {r.worst:.6f}. '
                       f'Максимум меньшей широты {r.breadth_min}. Улучшили A дважды {r.better_both}/10. '
                       +('Оставить для анализа переноса.' if r.better_both else 'Не повторять этот набор.')]
            rows+=['']
        if n==start+29:
            compare(rows,a,start,n)
            rows+=['Контроль архитектуры после первых тридцати. Уточнить границы, если различия внутри десяток малы '
                   'относительно проигрыша. Проверить конкурирующую гипотезу по независимому сигналу, '
                   'не выбирать задним числом лучшие годы. Сопоставление направлений дано в пересмотре серии.','']
    return rows


if __name__=='__main__':
    assert __debug__ and sys.argv[2:] in ([],['--write'])
    for w in range(1,int(sys.argv[1])+1):
        rows=series(w)
        cuts=[i for i,line in enumerate(rows) if line.startswith("## ") and line.split()[1].isdigit()]
        assert len(cuts)==50
        header=rows[:cuts[0]]
        summary=list(header)
        for k in range(5):
            n=1634+(w-1)*50+k*10
            name=f"R{n}_{n+9}.md"
            body=rows[cuts[k*10]:cuts[k*10+10] if k<4 else len(rows)]
            text="\n".join(header+body).rstrip()+"\n"
            summary.extend([f"## [Круги {n}–{n+9}]({name})",""])
            summary.extend(body[body.index(f"### Решение после {n+9}"):])
            p=HERE/name
            if sys.argv[2:] and not p.exists():
                p.write_text(text)
            assert text==p.read_text()
        p=HERE/f'ROUND{w}.md'
        content="\n".join(summary).rstrip()+"\n"
        if sys.argv[2:] and not p.exists():
            p.write_text(content)
        assert content==p.read_text()
        print('ROUND',w,len(rows))
