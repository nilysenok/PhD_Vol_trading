"""Round46 report uses original17 selection sidecar, never active-only victory."""
import json
import pandas as pd
import cel_run as R
import cel_grid46 as G
import cel_select46 as PICK
import cel_doc38b as B
import cel_kal as KAL

DOC46=R.CEL.parent/'CEL_KRUG46.md'
VOL46=R.CEL/'vol_krug46.json'
SELECTION46=R.CEL/'selection46.csv'

def build(df,selection=None,stats=None,control=None):
    selection=pd.read_csv(SELECTION46,keep_default_na=False) if selection is None else selection
    stats=json.loads(VOL46.read_text()) if stats is None else stats
    control=json.loads((R.CEL/'control46.json').read_text()) if control is None else control
    named,none,dropped=PICK.select46(selection)
    by=df.set_index('name');pick=selection.set_index('name')
    factor=KAL.dev_factor()
    ids={n:f'{f}{i:02}' for f in G.FAMILY_RU46 for i,n in enumerate(G.family_nodes(f),1)}
    lines=['Кандидаты по исходному mean17: '+(str(named) if named else 'нет'),'',
           '# CEL_KRUG46 — разработка ≤30.12.2021','',
           'Выбор по selection46.csv: orig17 + календарная доходность. Исторические wr_t/mera_k сохранены рядом. Нулевая мера по активным не объявляет победу по orig17.',
           'Основной названный кандидат только +dv. Raw/reference/exd справочные; численные столбцы sidecar24 сохранены для обоих вариантов.',
           'ОТСТУПЛЕНИЕ38 сохранено: окна/пороги wpa — одна идея; исторический shadow C02 N3p50 неизменён. Круг46 — прошлые формы доходностей, направление gap/body, без прогнозов.',
           'A: lag1 autocorr20/60×0/15. B: downside squares20/60×35/50. C: gap/body disagreement20/40×25/50. Все признаки на previous-own k и одном ORIGINAL старте; shadow всегда C02 N3p50. HH126/return63/abs63/S50/mf прежние.',
           f"Точный исторический floor S4x wr_orig: {control['wr_orig']!r}; SHA256 ряда: {control['sha256']}",
           f"Сравнительный C02 wr_orig: {control['comparison_wr_orig']!r}; SHA256 ряда: {control['comparison_sha256']}. C02 не повышает admission floor.",'',
           'Семейства без кандидата: '+str(none),
           'Перекрытие с открытыми рядами требует отдельного допуска; это отчёт разработки.','']
    for n,id_ in ids.items():
        lines += [f'- **{id_}**: `{n}`']
    fields=[('Шарп','sharpe'),('дох.кал%','ret_k'),('эксп%','expo'),('сделок/г','tpy_k'),('прос%','dd'),('orig17%','wr'),('active%','wr_t'),('Шарп1','sharpe_h1'),('Шарп2','sharpe_h2'),('next','sharpe_next'),('dd_port%','dd_port'),('activeмера%','mera_k')]
    for fam in G.FAMILY_RU46:
        lines += ['',f'## {fam} {G.FAMILY_RU46[fam]}','']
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
                    known=sum(x.get('known_finance_days',x['blocked_days'] if x['blocked_positive_pct'] is not None else 0) for x in a)
                    unknown=sum(x.get('unknown_finance_days',x['blocked_days'] if x['blocked_positive_pct'] is None else 0) for x in a)
                    weighted=sum(x['blocked_positive_pct']*x.get('known_finance_days',x['blocked_days']) for x in a if x['blocked_positive_pct'] is not None)
                    positive=f'{weighted/known:.3f}' if known else '—'
                    yy.append([year,sum(x['episodes'] for x in a),sum(x['rejected'] for x in a),sum(x['phase_exits'] for x in a),known,unknown,positive,'UNKNOWN' if unknown else positive])
                    why.append([year]+[sum(x['reasons'].get(reason,0) for x in a) for reason in ('history','unit','constant','threshold','accepted')])
                lines += ['', 'ORIGINAL фазы до аллокации. На одном исходном старте A фиксирует допуск lag1-корреляции, B — доли отрицательных квадратов, C — расхождения знаков gap/body; решение действует до original b0. Unit-cut/место/месяц не создаёт новый старт. Ночь/D/комиссия сохранены.',B.block(['год','фаз','откл','вых','изв.д','unk.д','изв+%','общ+%'],yy)]
                lines += ['', 'При несопоставимом денежном leg весь hypothetical attribution stream бумаги UNKNOWN; структурные дни сохранены. Известная доля относится только к известным дням. Результат совместный: unit-quality и правило, без отдельного вывода об alpha. Причины решения: history, unit, constant (нулевая дисперсия A), threshold, accepted.',B.block(['год','ист','unit','const','порог','доп'],why)]
                lines += ['', 'Исторический WPA shadow: '+str(st['wpa_shadow_control'])]
    text='\n'.join(lines)+'\n';inside=False
    for line in text.splitlines():
        if line.startswith('```'): inside=not inside
        elif inside and len(line)>60: raise ValueError('table exceeds60: '+line)
    return text

