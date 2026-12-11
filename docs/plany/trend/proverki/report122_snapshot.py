"""Prepared read-only handoff; requires parent's later execution signal."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
OUT = Path('/tmp/trend122_report')
sys.path.insert(0, str(ROOT / 'scripts/trend'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pending-registry', type=Path, required=True)
    args = ap.parse_args()
    import numpy as np
    import pandas as pd
    import chest_lib as CL
    import cel_run as R
    import cel_metr as M
    import cel_wrt as W
    import cel_kal as K
    import cel_svod as SV
    import cel_vorota as V
    import cel_itog_lib as L
    import cel_itog3_calc as C3
    import cel_itog3_dev as DV
    import cel_dannye as D
    import cel_bd as BD
    import cel_celi17 as ORIG

    protected = set((ROOT / 'scripts/trend').glob('*.py'))
    protected.update(R.CEL.parent.glob('*.md'))
    protected.add(Path(__file__))
    audit_path = R.CEL.parent/'proverki/proverka122_result.json'
    protected.add(audit_path)
    protected.add(D.RATE_MACRO)
    rate_sources = [p for pat in CL.AI.RATE_PATTERNS for p in CL.AI.MSP.glob(pat)]
    protected.update(rate_sources)
    protected.update(R.CEL.glob('*.csv'))
    protected.add(args.pending_registry)
    def hashes(paths):
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    before = hashes(protected)
    prefix = R.REESTR.read_bytes()
    data = args.pending_registry.read_bytes()
    assert len(pd.read_csv(R.REESTR)) == 2529, 'unreviewed root snapshot'
    assert hashlib.sha256(data).hexdigest() == 'eb08972f86fd68caab2544a6654b912c01d177b850f63e0911e4994628f73175'
    assert data.startswith(prefix), 'pending registry not byte-prefix extension'
    frame = pd.read_csv(args.pending_registry)
    canonical = SV.read_reestr_all()
    assert len(frame) == 2529, 'pending scope changed'
    assert hashlib.sha256(audit_path.read_bytes()).hexdigest() == 'd5351ab8f2eca083f84dbc1b0a44a43479b6f47bd5228091a78f82b081caf0a2'
    audit = json.loads(audit_path.read_text())
    assert audit['opening'] == 122
    assert set(frame.iloc[2481:]['krug']) == {41, 42}
    assert len(frame.iloc[2481:]) == 48
    assert not set(frame.iloc[len(canonical):].name) & set(canonical.name)
    rows = V.read_rows(V.VOROTA)
    assert len(rows) == 122
    best = ORIG.best_pair(ORIG.load_pairs())
    assert best['num'] == 122, 'original17 best changed'
    row = next(r for r in rows if int(r['num']) == 122)
    assert [row['s3'],row['s4']] == audit['names']
    series_root = R.CEL / 'vorota'
    bdrows = [x for x in BD.read_bd(R.CEL / BD.NAME)
              if int(x['num']) == 122 and x['period'] == K.MAIN]
    assert len(bdrows) == 1
    raw_names = {s: bdrows[0][s + '_base'] for s in ('S3', 'S4')}
    index = canonical.set_index('name')
    for s in ('S3', 'S4'):
        assert raw_names[s] == index.loc[row[s.lower()], 'base']
        assert row[s.lower()].endswith('+dv')
        assert raw_names[s] == row[s.lower()][:-3], 'raw base is not exact stem'
    wanted_exd = tuple(row[s][:-3] + '+exd' for s in ('s3', 's4'))
    twins = [x for x in rows if (x['s3'], x['s4']) == wanted_exd]
    assert len(twins) <= 1
    paths = set((series_root / '122').glob('*.parquet'))
    paths.update(R.CEL / row[s] / 'daily.parquet' for s in ('s3', 's4'))
    if twins:
        paths.update((series_root / twins[0]['num']).glob('*.parquet'))
    missing = [p for p in paths if not p.is_file()]
    assert not missing, f'missing saved input: {missing}'
    saved_before = hashes(paths)
    saved_allowed = {p.resolve() for p in paths}
    reads = []
    original_read_parquet = pd.read_parquet

    def bounded_saved_read(path, *positional, **kwargs):
        p = Path(path).resolve()
        if p in saved_allowed:
            cutoff = '2026-02-04' if series_root.resolve() in p.parents else '2021-12-31'
            bound = pd.Timestamp(cutoff)
            filters = kwargs.get('filters') or []
            if not isinstance(filters, list) or any(not isinstance(f, tuple) for f in filters):
                raise ValueError('unsupported saved ledger filters')
            kwargs['filters'] = filters + [('date', '<', bound)]
            data = original_read_parquet(path, *positional, **kwargs)
            dates = pd.to_datetime(data['date'])
            assert len(dates) and dates.notna().all(), f'empty/invalid saved dates: {p}'
            assert dates.max() < bound, f'saved ledger cutoff violated: {p}'
            reads.append({'path': str(p), 'filters': repr(kwargs['filters']),
                          'first': str(dates.min()), 'last': str(dates.max()),
                          'rows': len(data), 'kind': 'saved ledger'})
            return data
        if p == D.RATE_MACRO.resolve():
            assert kwargs.get('filters') == D._cut_filter('date', D.LAST['razrabotka'])
            data = original_read_parquet(path, *positional, **kwargs)
            dates = pd.to_datetime(data['date'])
            assert len(dates) and dates.max() < pd.Timestamp('2021-12-31')
            reads.append({'path': str(p), 'filters': repr(kwargs['filters']),
                          'last': str(dates.max()), 'rows': len(data), 'kind': 'historical rate'})
            return data
        raise PermissionError(f'unapproved parquet read: {p}')

    pd.read_parquet = bounded_saved_read
    saved = L.load_pair(122, row, series_root)
    rate = CL.kr_diss()
    dev_rate = D.read_rate('razrabotka')

    def projection(w, s, kr, period=K.MAIN, exclude=None):
        values = C3.values_without(w, kr, s, period, year=exclude)
        _, start, end, _ = next(x for x in K.PERIODS if x[0] == period)
        mask = M.rows_of(w, start, end)
        if exclude is not None:
            mask &= pd.DatetimeIndex(w.dates).year != exclude
        wr, active = W.wr_pair(w, mask)
        tr = M.ticker_rows(w, mask, D.TICKERS)
        assert len(tr) == 17, 'original17 coverage incomplete'
        out = {k: values[k] for k in ('sharpe', 'ret_k', 'expo', 'tpy_k', 'dd')}
        out.update(wr_orig=wr, wr_active=active)
        out['lags'] = ORIG.measure((out['sharpe'], out['ret_k'], out['dd'], wr), s)
        out['measure'] = max(out['lags'])
        return out

    def pair(values):
        lag = max(values[s]['measure'] for s in ('S3', 'S4'))
        return {**values, 'measure': lag,
                'level': ORIG.level(lag, [values[s]['sharpe'] for s in ('S3', 'S4')])}

    main_values = pair({s: projection(saved[s][0], s, rate) for s in ('S3', 'S4')})
    main_metadata = [x for x in K.read_csv_rows(R.CEL/K.NAME)
                     if int(x['num']) == 122 and x['period'] == K.MAIN]
    assert len(main_metadata) == 1
    for s in ('S3','S4'):
        main_values[s]['sharpe_kal'] = float(main_metadata[0][s+'_sharpe_kal'])
    for strat in ('S3','S4'):
        av=audit['strategies'][strat]['aggregate_saved']
        for field,key in {'sharpe':'sharpe','sharpe_kal':'sharpe_calendar','ret_k':'return_calendar','expo':'exposure_mean17',
                          'tpy_k':'trades_calendar','dd':'drawdown_mean17','wr_orig':'win_mean17'}.items():
            assert abs(main_values[strat][field]-av[key])<1e-8, f'audit mismatch {strat}/{field}'
    assert abs(main_values['measure']-.0075501464953797)<1e-12
    next_values = pair({s: projection(saved[s][1], s, rate) for s in ('S3', 'S4')})
    without2023 = pair({s: projection(saved[s][0], s, rate, exclude=2023)
                        for s in ('S3', 'S4')})
    years = {}
    dev = {}
    for s in ('S3', 'S4'):
        wc, wn = saved[s]
        year_rows = L.period_rows(wc, wn, rate)
        expo = DV.expo_by_period(wc, L.PERIODS)
        years[s] = [dict(x, expo_card=ex) for x, ex in zip(year_rows, expo)]
        r = index.loc[row[s.lower()]]
        out = {k: float(r[k]) for k in ('sharpe', 'ret_k', 'expo', 'tpy_k', 'dd')}
        out.update(wr_orig=float(r['wr']), wr_active=float(r['wr_t']))
        out['lags'] = ORIG.measure((out['sharpe'], out['ret_k'], out['dd'], out['wr_orig']), s)
        out['measure'] = max(out['lags'])
        dp = DV.dev_point(frame, row[s.lower()], s, dev_rate)
        dev[s] = {**out, 'years': dp['years'], 'expo_years': dp['expo']}
    raw = None
    raw_equivalence = {}
    raw_paths = {s: series_root/'122'/(raw_names[s]+'.parquet') for s in ('S3','S4')}
    if all(p.is_file() for p in raw_paths.values()):
        raw_ws = {s: R.load_series(raw_paths[s])[0] for s in ('S3','S4')}
        raw = pair({s: projection(raw_ws[s],s,rate) for s in ('S3','S4')})
        for s in ('S3','S4'):
            a,b = saved[s][0],raw_ws[s]
            same = {'dates':np.array_equal(a.dates,b.dates), 'scale':a.scale==b.scale}
            for key in ('P','C','Ct','E','M'):
                av,bv=getattr(a,key),getattr(b,key)
                same[key]=(av is None and bv is None) if av is None or bv is None else np.array_equal(av,bv,equal_nan=True)
            # Do not transfer the proof for112 to this WPA strategy.
            # Classify this saved contrast only after checking every state field.
            credit_path=series_root/'122'/(row[s.lower()]+'.zach.parquet')
            credit=R.load_series(credit_path)[0]
            error=float(np.max(np.abs(a.G-b.G-credit.G)))
            raw_equivalence[s]={'same_state_and_costs':same,'dividend_credit_max_error':error,
                                'credit_only':all(same.values()) and error<1e-12}
    net_dividend_attribution = {}
    for strat in ('S3','S4'):
        cp=series_root/'122'/(row[strat.lower()]+'.zach.parquet')
        if cp.is_file():
            credit=R.load_series(cp)[0]
            main=saved[strat][0]
            assert np.array_equal(main.dates,credit.dates)
            keep=M.rows_of(main,*L.WIN)
            net_dividend_attribution[strat]={'source':str(cp),'saved_credit_port_sum_percent':
                                            float(np.mean(credit.G[keep],axis=1).sum()*100),
                                            'credit_G_sha256':hashlib.sha256(credit.G.tobytes()).hexdigest()}
        else:
            net_dividend_attribution[strat]={'status':'no exact saved zach attribution'}
    exd = None
    if twins:
        exact_paths = [series_root/twins[0]['num']/(name+'.parquet') for name in wanted_exd]
        if all(p.is_file() for p in exact_paths):
            ws = L.load_pair(twins[0]['num'], twins[0], series_root)
            exd = {'opening': int(twins[0]['num']), 'names': wanted_exd,
                   'values': pair({s: projection(ws[s][0], s, rate) for s in ('S3', 'S4')})}
    _, attempts = SV.attempts_table(frame, len(rows))
    assert attempts == len(frame) + 80 == 2609
    assert (len(rows)+2,attempts+len(rows)+2)==(124,2733)
    counts = {'registry_status': 'explicit pending2529; canonical count shown separately',
              'canonical_rows': len(canonical), 'pending_rows': len(frame),
              'attempts': attempts, 'numbered_openings': len(rows), 'extra_views': 2,
              'primary_N': (len(rows)+2, attempts+len(rows)+2),
              'legacy_N': (len(rows), attempts+len(rows))}
    dsr = []
    for s in ('S3', 'S4'):
        ps = L.port_series(saved[s][0], M.rows_of(saved[s][0], *L.WIN), rate)
        samples = {'rows': [float(x[s+'_sharpe']) for x in rows],
                   'points': DV.distinct_trials(rows, s)}
        for sample, trials in samples.items():
            for kind in ('primary_N', 'legacy_N'):
                for n in counts[kind]:
                    dsr.append({'strat': s, 'sample': sample, 'count_kind': kind,
                                'N': n, 'n_observed': len(trials), 'result': L.dsr(ps, trials, n)})
    sign, _ = SV.sign_rows(frame, rows)
    pd.read_parquet = original_read_parquet
    result = {'best': 122, 'audit_source': str(audit_path), 'bounded_reads': reads,
              'saved_net_dividend_attribution':net_dividend_attribution, 'definition': 'original17/calendar', 'counts': counts,
              'main': main_values, 'next': next_values, 'years': years,
              'without2023': without2023, 'development': dev,
              'raw_base_names': raw_names, 'raw_base': raw, 'exact_exd': exd,
              'raw_main_equivalence': raw_equivalence,
              'dividend_caveat': ('Exact saved raw base and zach contrast for122 only. '
                                  'Credit-only classification requires same dates/scale/P/C/Ct/E/M '
                                  'and main.G-base.G == saved zach.G; otherwise differences remain explicit. '
                                  'No proof is transferred from112 and no nearest exd is substituted.'),
              'DSR': dsr, 'sign': sign,
              'DSR_caveat': 'N includes2missing views; variance uses available122 rows or distinct points only.',
              'root_sha256': before, 'saved_series_sha256': saved_before}
    assert hashes(protected) == before
    assert hashes(paths) == saved_before
    def normalize(x):
        if isinstance(x, dict): return {str(k): normalize(v) for k,v in x.items()}
        if isinstance(x, (list, tuple)): return [normalize(v) for v in x]
        if hasattr(x, 'item'): x = x.item()
        if isinstance(x, float) and not math.isfinite(x): return None
        return x
    OUT.mkdir(exist_ok=True)
    (OUT/'result.json').write_text(json.dumps(normalize(result),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    lines = ['# Отдельный отчёт по открытию122, цель не достигнута', '',
             f'Реестр root {len(canonical)}, pending {len(frame)}; только сохранённые ряды.',
             'Определение целей: original17, календарная доходность.', '', '```',
             'Показатель              S3        S4']
    for label,key in [('Шарп','sharpe'),('Шарп кал.','sharpe_kal'),('Дох. кал.,%','ret_k'),('Эксп,%','expo'),
                      ('Сделок/г','tpy_k'),('Просадка,%','dd'),('Дней+ orig17,%','wr_orig')]:
        lines += [f'{label:<21} {main_values["S3"][key]:9.4f} {main_values["S4"][key]:9.4f}']
    for j,label in enumerate(('Лаг Ш,%','Лаг дох,%','Лаг прос,%','Лаг дней,%')):
        lines += [f'{label:<21} {100*main_values["S3"]["lags"][j]:9.4f} {100*main_values["S4"]["lags"][j]:9.4f}']
    lines += [f'Мера пары,% {100*main_values["measure"]:.5f}; планка{main_values["level"]}', '```', '']
    for title,value in [('Основной',main_values),('Без2023',without2023),('Raw-base',raw)]:
        if value is None:
            lines += [title+': точные сохранённые ряды отсутствуют.','']
            continue
        lines += [title,'','```','str   Sharpe   ret_cal%  wr_orig%']
        lines += [f'{s} {value[s]["sharpe"]:9.4f} {value[s]["ret_k"]:10.4f} {value[s]["wr_orig"]:9.4f}' for s in ('S3','S4')]
        lines += [f'Мера пары,% {100*value["measure"]:.5f}; планка{value["level"]}']
        lines += ['```','']
    lines += ['Тот же вариант на разработке2015–2021','','```',
              'str   Sharpe   ret_cal%  expo%   wr_orig%']
    for s in ('S3','S4'):
        value=dev[s]
        lines += [f'{s} {value["sharpe"]:9.4f} {value["ret_k"]:10.4f} {value["expo"]:6.2f} {value["wr_orig"]:9.4f}']
    lines += ['```','']
    if exd is None:
        lines += ['Точная пара exd не открывалась; ближайшая не подставляется.','']
    else:
        lines += [f'Точная пара exd, открытие{exd["opening"]} (справочно):','','```']
        for s in ('S3','S4'):
            value=exd['values'][s]
            lines += [f'{s} Ш {value["sharpe"]:.4f} дох {value["ret_k"]:.4f}% дни {value["wr_orig"]:.4f}%']
        lines += ['```','']
    lines += ['Годы: Шарп / доходность за год,% / экспозиция,%','','```']
    for j in range(len(years['S3'])):
        a,b=years['S3'][j],years['S4'][j]
        def cell(x):
            sh='—' if not math.isfinite(x['sharpe_c']) else f'{x["sharpe_c"]:.2f}'
            return f'{sh:>5}/{x["sum_c"]:6.2f}/{x["expo_card"]:5.1f}'
        lines += [f'{a["period"]:<12} {cell(a)} {cell(b)}']
    lines += ['```','','2026: доходность за период до03.02, не годовая.',
              'Прочие доходности и число сделок — в календарный год.',
              'Raw-base взят из точных метаданных122, не из соседней стратегии.',
              'Проверка кредитного контраста выполняется заново для каждой S3/S4.']
    for strat,evidence in raw_equivalence.items():
        lines += [f'{strat}: credit-only={evidence["credit_only"]};',
                  f'ошибка Gmain-Gbase-zach={evidence["dividend_credit_max_error"]:.3g}.']
    for strat,evidence in net_dividend_attribution.items():
        if 'saved_credit_port_sum_percent' in evidence:
            lines += [f'{strat}: saved net-div credit за период, п.п.:',
                      f'{evidence["saved_credit_port_sum_percent"]:.6f}.']
        else:
            lines += [f'{strat}: точная saved-zach атрибуция отсутствует.']
    if any(not x['credit_only'] for x in raw_equivalence.values()):
        lines += ['Состояния/затраты или credit различаются: это составной контраст;',
                  'смысл сигнального отличия требует отдельной статической проверки.']
    lines += ['EXD показан только при точном уже открытом совпадении обоих имён.',
              'Планка по EXD не называется. Отсутствие не восстанавливается моделью.',
              'ДисперсияDSR по доступным122 строкам, два просмотра только вN.']
    lines += ['',f'Попыток{attempts}; открытий{len(rows)}+2просмотра.',
              f'PrimaryN={counts["primary_N"]}; legacyN={counts["legacy_N"]}.',
              '', '```','str N    variance  count       DSR']
    for item in dsr:
        count='main' if item['count_kind']=='primary_N' else 'old'
        lines += [f'{item["strat"]} {item["N"]:4} {item["sample"]:>8} {count:>6} {item["result"]["dsr"]:9.5f}']
    lines += ['```','','Знак по реальным dev/selection metadata:','','```']
    for key,(yes,total) in sign.items():
        lines += [f'{key}: {yes}/{total} ({100*yes/total:.2f}%)']
    lines += ['```','']
    inside=False
    for line in lines:
        if line=='```': inside=not inside
        elif inside and len(line)>60: raise ValueError('table width60')
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'best':122,'counts':counts,'sign':sign},ensure_ascii=False))


if __name__ == '__main__':
    main()
