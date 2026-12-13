"""Round42 report uses original17 selection sidecar, never active-only victory."""
import json
import pandas as pd
import cel_run as R
import cel_grid42 as G
import cel_select42 as PICK
import cel_doc38b as B
import cel_kal as KAL

DOC42=R.CEL.parent/'CEL_KRUG42.md'
VOL42=R.CEL/'vol_krug42.json'
SELECTION42=R.CEL/'selection42.csv'

def build(df,selection=None,stats=None,control=None):
    selection=pd.read_csv(SELECTION42,keep_default_na=False) if selection is None else selection
    stats=json.loads(VOL42.read_text()) if stats is None else stats
    control=json.loads((R.CEL/'control42.json').read_text()) if control is None else control
    named,none,dropped=PICK.select42(selection)
    by=df.set_index('name');pick=selection.set_index('name')
    factor=KAL.dev_factor()
    ids={n:f'{f}{i:02}' for f in G.FAMILY_RU42 for i,n in enumerate(G.family_nodes(f),1)}
    lines=['Кандидаты по исходному mean17: '+(str(named) if named else 'нет'),'',
           '# CEL_KRUG42 — разработка ≤30.12.2021','',
           'Выбор по selection42.csv: orig17 + календарная доходность. Исторические wr_t/mera_k сохранены рядом. Нулевая мера по активным не объявляет победу по orig17.',
           'Основной названный кандидат только +dv. Raw/reference/exd справочные; численные столбцы sidecar24 сохранены для обоих вариантов.',
           'ОТСТУПЛЕНИЕ38 сохранено: окна/пороги wpa — одна идея. Круг42 содержит weekly/churn/retest идеи.',
           'A: Sunday строго раньше дня сигнала, первая/пустая неделя не сжимаются. B: прошлые исходные фазы до текущей сессии. C: close-only ранее наблюдённый dip, затем reclaim/timeout; исходный m сохранён.',
           f"Точный wr_orig основы: {control['wr_orig']!r}; SHA256 ряда: {control['sha256']}",'',
           'Семейства без кандидата: '+str(none),
           'Перекрытие с открытыми рядами требует отдельного допуска; это отчёт разработки.','']
    for n,id_ in ids.items():
        lines += [f'- **{id_}**: `{n}`']
    fields=[('Шарп','sharpe'),('дох.кал%','ret_k'),('эксп%','expo'),('сделок/г','tpy_k'),('прос%','dd'),('orig17%','wr'),('active%','wr_t'),('Шарп1','sharpe_h1'),('Шарп2','sharpe_h2'),('next','sharpe_next'),('dd_port%','dd_port'),('activeмера%','mera_k')]
    for fam in G.FAMILY_RU42:
        lines += ['',f'## {fam} {G.FAMILY_RU42[fam]}','']
        for n in G.family_nodes(fam):
            raw=n[:-3];pair=[n,raw]
            rows=[[label]+[f'{by.loc[x,key]*(100 if key=="mera_k" else 1):.6g}' for x in pair] for label,key in fields]
            rows += [[label]+[f'{100*pick.loc[x,key]:.6g}' for x in pair] for label,key in [('origмера%','mera_orig_k'),('origK%','K_orig_k'),('лагШ%','lag_sharpe'),('лагдох%','lag_ret_calendar'),('лагпрос%','lag_dd'),('лагorigдни%','lag_wr_orig')]]
            rows += [['next дох.кал%']+[f'{by.loc[x,"ret_next"]*factor:.6g}' for x in pair]]
            lines += [f'### {ids[n]}','',B.block(['показатель','dv','raw'],rows),'',f"Допуск: {pick.loc[n,'eligible']}; {pick.loc[n,'reason']}"]
            for name in pair:
                st=stats[name];per=st['individual'];large=[x['wr_orig_ticker'] for x in per if x['days']>=30]
                active=sum(x['days']>0 for x in per)
                lines += ['',f"Номинальный legacy scale {st['nominal_legacy_scale']}; фактический баровый max вес,% {100*st['actual_bar_weight_max']}; max сумма,% {100*st['actual_bar_weight_sum_max']}. Номинальный scale не объявляется постоянным фактическим весом; G73 не исправлялся.",st['time_proof']]
                lines += ['',f"Шарп календарный {st['sharpe_calendar']}; комиссия за весь период,% {st['commission_total_pct']}; корреляция с основой {st['base_net_correlation']}; точное совпадение P/G/C {st['exact_base_duplicate']}"]
                lines += ['',('dv' if name==n else 'raw')+f'; активных {active}/17; доля без<30 (диагностика): '+(str(sum(large)/len(large)) if large else 'нет'),'',B.block(['бумага','дней позиции','доля%'],[[x['ticker'],x['days'],f"{x['wr_orig_ticker']:.5g}"] for x in per])]
                yy=[]
                why=[]
                for year in range(2015,2022):
                    a=[v[str(year)] for v in st['episode_diagnostics'].values()]
                    days=sum(x['blocked_days'] for x in a)
                    weighted=sum((x['blocked_positive_pct'] or 0)*x['blocked_days'] for x in a)
                    yy.append([year,sum(x['episodes'] for x in a),sum(x['rejected'] for x in a),sum(x['delayed'] for x in a),sum(x['waiting'] for x in a),sum(x['timeouts'] for x in a),days,f'{weighted/days:.3f}' if days else '—'])
                    why.append([year]+[sum(x['reasons'][reason] for x in a) for reason in ('history','invalid','threshold')])
                lines += ['', 'Удалённые/ожидавшие фазы до аллокации. A/B решают на начале; C последовательно по closes. Задержки/отказы относятся к году начала, таймаут — к году решения.',B.block(['год','фаз','откл','задерж','ждут','тайм','дней','приб%'],yy)]
                lines += ['',B.block(['год','нет истории','invalid','порог'],why)]
    text='\n'.join(lines)+'\n';inside=False
    for line in text.splitlines():
        if line.startswith('```'): inside=not inside
        elif inside and len(line)>60: raise ValueError('table exceeds60: '+line)
    return text

