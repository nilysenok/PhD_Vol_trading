# coding: utf-8
"""Saved-only round49 report: book structure and original17 calendar selection."""
import json
import pandas as pd
import cel_run as R
import cel_grid49 as G
import cel_select49 as PICK
import cel_doc38b as B
import cel_kal as KAL
DOC49=R.CEL.parent/'CEL_KRUG49.md'
VOL49=R.CEL/'vol_krug49.json'
SELECTION49=R.CEL/'selection49.csv'

def build(df,selection=None,stats=None,control=None,outcomes=None,*,saved_paths=None):
    import cel_run49 as RUN
    namespace=RUN.validate_saved_paths49(saved_paths)
    selection=PICK.load_selection49(namespace['SELECTION49'],outcomes,saved_paths=namespace) if selection is None else selection
    stats=json.loads(namespace['VOL49'].read_text()) if stats is None else stats
    control=json.loads(namespace['CONTROL49'].read_text()) if control is None else control
    outcomes=json.loads(namespace['OUTCOMES49'].read_text()) if outcomes is None else outcomes
    named,none,dropped=PICK.select49(selection);by=df.set_index('name');pick=selection.set_index('name');factor=KAL.dev_factor()
    ids={n:f'{f}{i:02}' for f in G.FAMILY_RU49 for i,n in enumerate(G.family_nodes(f),1)}
    lines=['# CEL_KRUG49: разработка по 30.12.2021','',
           'Основные определения: исходные 17 бумаг, inactive0 и календарная доходность. Прежние столбцы по активным дням остаются диагностикой.',
           'Одна семья: fixed native A128 и исходная H1 phase S3h, спроецированная на actual ownH4 source-event. Teacher m=1, общий C02 top3; cash или rotate.',
           'К воротам допускается только dv. Raw/exd справочные. Shadow C02 WPA504/p50/min20 и оцениваемая S3h сохранены.',
           'Native книги соединяются устойчивым affine до единственного cm, лага и комиссии. Одна месячная top3, union≤3. Номинальный scale17/3 фиксирован; желаемые и реально удержанные веса проверяются отдельно.',
           'Две внешние книги A/T; anchor сохраняет внутренние1/3+2/3. На unit-valid примерах одинаковые native книги воспроизводят первую книгу точно. Неопределённые денежные переходы прежнего C02 не копируются: обязательные отказы 44.1 показаны отдельно, без заявления о alpha новой стратегии.',
           'Состояния непрерывны от начала источника; H1 membership проверяется по прежнему aggregation; same legacy ownH4 event, без новой UTC certification. На годе, половине или воротах нет перезапуска. UNKNOWN нужных денег или выхода блокирует всю точку, не заменяется нулевой прибылью.',
           f"Прежний floor S4x: {control['wr_orig']!r}; source SHA {control['sha256']}",
           f"C02 только для сравнения: {control['comparison_wr_orig']!r}; SHA {control['comparison_sha256']}",
           'Названо до проверки перекрытия с историей: '+str(named),'Без кандидата: '+str(none),
           'Допуск по истории использует первые 129 открытий и отдельную численную проверку; резерв или none допустимы.','']
    lines += ['',f"Объявлено {outcomes['declared8']}; попыток {outcomes['started8']}; сохранено реальных {outcomes['completed_points']}; blocked {len(outcomes['blocked_points'])}.",'UNKNOWN семейства не допускаются; K отсутствующего соседа не заменяется нулём.',json.dumps(outcomes['family_eligibility'],ensure_ascii=False,sort_keys=True)]
    for x in outcomes['blocked_points']:lines.append('BLOCKED: '+x['name']+'; '+json.dumps(x['refusal'],ensure_ascii=False,sort_keys=True))
    for n,id_ in ids.items():lines.append(f'- {id_}: `{n}`')
    fields=[('Sharpe','sharpe'),('ret.cal%','ret_k'),('exposure%','expo'),('trades/y','tpy_k'),('DD%','dd'),('orig17%','wr'),('active%','wr_t'),('half1','sharpe_h1'),('half2','sharpe_h2'),('next','sharpe_next'),('port.DD%','dd_port')]
    for fam in G.FAMILY_RU49:
        lines+=['',f'## {fam} {G.FAMILY_RU49[fam]}','']
        for n in G.family_nodes(fam):
            pair=[n,n[:-3]];rows=[[label]+[f'{by.loc[x,key]:.6g}' if x in by.index else 'UNKNOWN' for x in pair] for label,key in fields]
            rows += [[label]+[f'{100*pick.loc[x,key]:.6g}' if x in pick.index and __import__('numpy').isfinite(pick.loc[x,key]) else 'UNKNOWN' for x in pair] for label,key in [('orig.measure%','mera_orig_k'),('orig.K%','K_orig_k')]]
            rows += [['next.ret.cal%']+[f'{by.loc[x,"ret_next"]*factor:.6g}' if x in by.index else 'UNKNOWN' for x in pair]]
            lines += [f'### {ids[n]}','',B.block(['metric','dv','raw'],rows),'',(f"Допуск: {pick.loc[n,'eligible']}; {pick.loc[n,'reason']}" if n in pick.index else 'Допуск UNKNOWN/unit-incomplete; реального ряда нет')]
            for name in pair:
                if name not in stats:continue
                v=stats[name];per=v['individual'];large=[x['wr_orig_ticker'] for x in per if x['days']>=30]
                lines += ['',('dv' if name==n else 'raw')+f"; scale {v['nominal_legacy_scale']}; books {v['book_count']}; live union {v['maxn']}; live per book {v['maxn_by_book']}",v['time_proof'], 'Внутренние книги anchor: '+json.dumps(v['anchor_internals'],sort_keys=True),
                          B.block(['cap','stock%','sum%'],[[label,f'{100*v[a]:.6g}',f'{100*v[b]:.6g}'] for label,a,b in [('desired','desired_weight_max','desired_weight_sum_max'),('held p','actual_bar_weight_max','actual_bar_weight_sum_max'),('held pp','actual_pp_weight_max','actual_pp_weight_sum_max')]])]
                lines += [B.block(['book','live','reviews','turn','empty'],[[i+1,b['max_live'],b['reviews'],f"{b['turnover']:.5g}",f"{b['empty_fraction']:.5g}"] for i,b in enumerate(v['book_detail'])]),
                          f"Commission% {v['commission_total_pct']}; base correlation {v['base_net_correlation']}; exact duplicate {v['exact_base_duplicate']}",
                          'Без бумаг с менее 30 днями — только диагностика: '+(str(sum(large)/len(large)) if large else 'undefined'),
                          B.block(['ticker','live.days','orig.WR%'],[[p['ticker'],p['days'],f"{p['wr_orig_ticker']:.6g}"] for p in per]),
                          'Причины состояний: '+json.dumps(v['state_reasons'],sort_keys=True),
                          'Бары, снятые unit-маской фазы: '+json.dumps(v['unit_phase_cut_bars'],sort_keys=True),
                          'Unit-маски пересмотров и составы книг по датам сохранены в vol_krug49.json.',v['money_attribution_scope']]
                summary=[]
                for label in sorted({k for by_t in v['state_summary'].values() for k in by_t}):
                    for year in range(2015,2022):
                        items=[by_t[label][str(year)] for by_t in v['state_summary'].values() if label in by_t]
                        summary.append([label,year]+[sum(x[k] for x in items) for k in ('raw_phases','live_own_days','new_vs_core_days','lost_vs_core_days')])
                lines += ['', 'Структурные фазы и бумаго-дни до аллокации, не прибыль книг:',B.block(['book','year','phase','days','new','lost'],summary)]
                lines += ['События и flags: '+json.dumps(v['event_summary'],sort_keys=True)]

    text='\n'.join(lines)+'\n';inside=False
    for line in text.splitlines():
        if line.startswith('```'):inside=not inside
        elif inside and len(line)>60:raise ValueError('table exceeds60: '+line)
    return text
