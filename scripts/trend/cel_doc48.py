# coding: utf-8
"""Saved-only round48 report: book structure and original17 calendar selection."""
import json
import pandas as pd
import cel_run as R
import cel_grid48 as G
import cel_select48 as PICK
import cel_doc38b as B
import cel_kal as KAL
DOC48=R.CEL.parent/'CEL_KRUG48.md'
VOL48=R.CEL/'vol_krug48.json'
SELECTION48=R.CEL/'selection48.csv'

def build(df,selection=None,stats=None,control=None,outcomes=None,*,saved_paths=None):
    import cel_run48 as RUN
    namespace=RUN.validate_saved_paths48(saved_paths)
    selection=PICK.load_selection48(namespace['SELECTION48'],outcomes,saved_paths=namespace) if selection is None else selection
    stats=json.loads(namespace['VOL48'].read_text()) if stats is None else stats
    control=json.loads(namespace['CONTROL48'].read_text()) if control is None else control
    outcomes=json.loads(namespace['OUTCOMES48'].read_text()) if outcomes is None else outcomes
    named,none,dropped=PICK.select48(selection);by=df.set_index('name');pick=selection.set_index('name');factor=KAL.dev_factor()
    ids={n:f'{f}{i:02}' for f in G.FAMILY_RU48 for i,n in enumerate(G.family_nodes(f),1)}
    lines=['# CEL_KRUG48: разработка по 30.12.2021','',
           'Основные определения: исходные 17 бумаг, inactive0 и календарная доходность. Прежние столбцы по активным дням остаются диагностикой.',
           'A: существенная смесь C02 и B60q50, cash/rotate. B: половина C02 и самостоятельная фаза средних. C: половина C02 и LONG-ONLY покупка перепроданности finite RSI.',
           'К воротам допускается только dv. Raw/exd справочные. Исходный teacher C02 WPA504/p50/min20 и S3h сохранены.',
           'Native книги соединяются устойчивым affine до единственного cm, лага и комиссии. Одна месячная top3, union≤3. Номинальный scale17/3 фиксирован; желаемые и реально удержанные веса проверяются отдельно.',
           'На unit-valid примерах одинаковые native книги воспроизводят первую книгу точно. Неопределённые денежные переходы прежнего C02 не копируются: обязательные отказы 44.1 показаны отдельно, без заявления о alpha новой стратегии.',
           'Состояния непрерывны от начала источника; дневной бар только собственный завершённый. На годе, половине или воротах нет перезапуска. UNKNOWN нужных денег или выхода блокирует всю точку, не заменяется нулевой прибылью.',
           f"Прежний floor S4x: {control['wr_orig']!r}; source SHA {control['sha256']}",
           f"C02 только для сравнения: {control['comparison_wr_orig']!r}; SHA {control['comparison_sha256']}",
           'Названо до проверки перекрытия с историей: '+str(named),'Без кандидата: '+str(none),
           'Допуск по истории использует первые 127 открытий и отдельную численную проверку; резерв или none допустимы.','']
    lines += ['',f"Объявлено {outcomes['declared24']}; попыток {outcomes['started24']}; сохранено реальных {outcomes['completed_points']}; blocked {len(outcomes['blocked_points'])}.",'UNKNOWN семейства не допускаются; K отсутствующего соседа не заменяется нулём.',json.dumps(outcomes['family_eligibility'],ensure_ascii=False,sort_keys=True)]
    if outcomes.get('version')=='composite-recovery48-v1':lines += [f"Composite recovery: actual starts {outcomes['actual_started_events']}; distinct {len(outcomes['distinct_started_names'])}; original failed {len(outcomes['original_failed_attempts'])}; reused8 без повторного денежного прогона."]
    for x in outcomes['blocked_points']:lines.append('BLOCKED: '+x['name']+'; '+json.dumps(x['refusal'],ensure_ascii=False,sort_keys=True))
    for n,id_ in ids.items():lines.append(f'- {id_}: `{n}`')
    fields=[('Sharpe','sharpe'),('ret.cal%','ret_k'),('exposure%','expo'),('trades/y','tpy_k'),('DD%','dd'),('orig17%','wr'),('active%','wr_t'),('half1','sharpe_h1'),('half2','sharpe_h2'),('next','sharpe_next'),('port.DD%','dd_port')]
    for fam in G.FAMILY_RU48:
        lines+=['',f'## {fam} {G.FAMILY_RU48[fam]}','']
        for n in G.family_nodes(fam):
            pair=[n,n[:-3]];rows=[[label]+[f'{by.loc[x,key]:.6g}' if x in by.index else 'UNKNOWN' for x in pair] for label,key in fields]
            rows += [[label]+[f'{100*pick.loc[x,key]:.6g}' if x in pick.index and __import__('numpy').isfinite(pick.loc[x,key]) else 'UNKNOWN' for x in pair] for label,key in [('orig.measure%','mera_orig_k'),('orig.K%','K_orig_k')]]
            rows += [['next.ret.cal%']+[f'{by.loc[x,"ret_next"]*factor:.6g}' if x in by.index else 'UNKNOWN' for x in pair]]
            lines += [f'### {ids[n]}','',B.block(['metric','dv','raw'],rows),'',(f"Допуск: {pick.loc[n,'eligible']}; {pick.loc[n,'reason']}" if n in pick.index else 'Допуск UNKNOWN/unit-incomplete; реального ряда нет')]
            for name in pair:
                if name not in stats:continue
                v=stats[name];per=v['individual'];large=[x['wr_orig_ticker'] for x in per if x['days']>=30]
                lines += ['',('dv' if name==n else 'raw')+f"; scale {v['nominal_legacy_scale']}; books {v['book_count']}; live union {v['maxn']}; live per book {v['maxn_by_book']}",v['time_proof'],
                          B.block(['cap','stock%','sum%'],[[label,f'{100*v[a]:.6g}',f'{100*v[b]:.6g}'] for label,a,b in [('desired','desired_weight_max','desired_weight_sum_max'),('held p','actual_bar_weight_max','actual_bar_weight_sum_max'),('held pp','actual_pp_weight_max','actual_pp_weight_sum_max')]])]
                lines += [B.block(['book','live','reviews','turn','empty'],[[i+1,b['max_live'],b['reviews'],f"{b['turnover']:.5g}",f"{b['empty_fraction']:.5g}"] for i,b in enumerate(v['book_detail'])]),
                          f"Commission% {v['commission_total_pct']}; base correlation {v['base_net_correlation']}; exact duplicate {v['exact_base_duplicate']}",
                          'Без бумаг с менее 30 днями — только диагностика: '+(str(sum(large)/len(large)) if large else 'undefined'),
                          B.block(['ticker','live.days','orig.WR%'],[[p['ticker'],p['days'],f"{p['wr_orig_ticker']:.6g}"] for p in per]),
                          'Причины состояний: '+json.dumps(v['state_reasons'],sort_keys=True),
                          'Бары, снятые unit-маской фазы: '+json.dumps(v['unit_phase_cut_bars'],sort_keys=True),
                          'Unit-маски пересмотров и составы книг по датам сохранены в vol_krug48.json.',v['money_attribution_scope']]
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
