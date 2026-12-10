"""Read-only independent check of round 28 from exported rows."""
from pathlib import Path
from math import floor, sqrt, erfc
import numpy as np
import pandas as pd

base = Path('data/regen/gl3v_gibrid')
forecast_end = pd.Timestamp('2026-02-03')
target_end = pd.Timestamp('2026-02-27')
max_date = max_tp = pd.Timestamp.min
checks = 0
max_diff = 0.0


def equal(left, right):
    global checks, max_diff
    np.testing.assert_allclose(left, right, atol=1e-12, rtol=1e-10)
    diff = np.abs(np.asarray(left) - np.asarray(right))
    max_diff = max(max_diff, float(np.max(diff, initial=0.0)))
    checks += int(diff.size)


def dates(frame):
    global max_date, max_tp
    max_date = max(max_date, frame.date.max())
    max_tp = max(max_tp, frame.tp.max())
    assert frame.date.max() <= forecast_end and frame.tp.max() <= target_end


def holm(values):
    order = np.argsort(values)
    corrected = np.empty(len(values))
    adjusted = 0.0
    for rank, i in enumerate(order):
        adjusted = max(adjusted, min(1.0, values[i] * (len(values)-rank)))
        corrected[i] = adjusted
    return corrected


def dm_stats(frame, h):
    count = frame.groupby('ticker').ticker.transform('size')
    daily = (frame.delta / count / 17).groupby(frame.date).sum().to_numpy()
    centered = daily - daily.mean()
    lag = max(h-1, floor(4 * (len(daily)/100)**(2/9)))
    variance = np.sum(centered**2)
    for k in range(1, lag+1):
        variance += 2 * (1-k/(lag+1)) * np.sum(centered[k:]*centered[:-k])
    z = daily.sum() / sqrt(variance)
    return [daily.sum(), z, erfc(abs(z)/sqrt(2))]


def audit(model):
    d = Path('docs/plany/gibrid/paket') / model
    years = pd.read_csv(d / 'PO_GODAM.csv')
    papers = pd.read_csv(d / 'PO_BUMAGAM.csv')
    horizons = pd.read_csv(d / 'PERIOD_2026.csv')
    dm = pd.read_csv(d / 'POPARNO.csv')
    tabl38 = pd.read_csv(d / 'TABL_3_8.csv')
    tabl37 = pd.read_csv(d / 'TABL_3_7.csv')
    columns = ('period h protiv raznost dm p1 p2 dm_hln p1_hln p2_hln p1_holm3 p2_holm3 p1_holm p2_holm p1_hln_holm3 p2_hln_holm3 p1_hln_holm p2_hln_holm T pometka').split()
    copy37 = tabl37.set_axis(columns, axis=1)
    source37 = dm[columns].copy()
    labels = {'full':'2017–2025','full_bez2022':'2017–2025 без 2022','T2019':'тест 2019','full2026':'2017–03.02.2026'}
    source37['period'] = source37.period.map(labels)
    pd.testing.assert_frame_equal(source37,copy37,atol=1e-14,rtol=1e-12)
    ranking = pd.read_csv(d / 'M17_PO_RYADAM.csv')
    coverage = pd.read_csv(d / 'VKLAD_OG_SH.csv')
    equal(coverage.m17_bez_og-coverage.m17_cepochki,coverage.prirashchenie)
    horizon_columns = [c for c in tabl37 if c.lower().startswith(('горизонт','h'))]
    if horizon_columns:
        equal(dm.h, tabl37[horizon_columns[0]])
    else:
        print(model, 'TABL_3_7.csv: missing horizon label')

    scores = {}
    for h in (1, 5, 22):
        periods = {
            'full': base / 'krug_28' / f'{model}_full_h{h}.parquet',
            'T2019': base / 'krug_28' / f'{model}_T2019_h{h}.parquet',
            'full2026': base / 'paket' / model / f'UREZ_{model}_h{h}.parquet',
        }
        sigma = pd.read_parquet(base / 'paket' / model / f'SIGMA_{model}_h{h}.parquet')
        dates(sigma)
        equal(np.square(sigma.sigma), sigma.f)
        future = pd.read_parquet(base/'krug_28'/f'{model}_Y2026_h{h}.parquet')
        source_sigma = pd.concat([pd.read_parquet(periods['full']), future])
        alignment = sigma.merge(source_sigma, on=['ticker','date','tp'], validate='one_to_one')
        equal(len(alignment), len(source_sigma))
        equal(alignment.f_x,alignment.f_y)
        for period, path in periods.items():
            r = pd.read_parquet(path)
            dates(r)
            ratio = r.rv / r.f
            r['q'] = ratio - 1 - np.log(ratio)
            if 'loss' in r:
                equal(r.q,r.loss)
            else:
                prepared = pd.read_parquet(base/'paket'/model/'vhod'/path.name)
                r = r.merge(prepared,on=['ticker','date','tp','rv','f'],validate='one_to_one')
                equal(len(r),len(prepared))
                equal(r.q,r.loss)
            equal(r.ticker.nunique(), 17)
            per_paper = r.groupby('ticker').q.mean()
            qlike = per_paper.mean()
            error = r.f - r.rv
            rmse, mae = sqrt(np.mean(error**2))*1e4, np.mean(abs(error))*1e4
            scores[period,h] = qlike
            y = years.query('period == @period and h == @h').set_index('god')
            equal(qlike, y.loc['итого','m17_gibrid'])
            influence = r.q/r.groupby('ticker').ticker.transform('size')/17
            yearly = influence.groupby(r.date.dt.year).sum()
            for year, rows in r.groupby(r.date.dt.year):
                equal(rows.groupby('ticker').q.mean().mean(), y.loc[str(year),'m17_gibrid'])
                equal(yearly[year], y.loc[str(year),'vklad_gibrid'])
                equal(yearly[year]/qlike, y.loc[str(year),'dolya_gibrid'])
            s = papers.query("period == @period and h == @h and vid == 'bumaga'").set_index('bumaga').qlike_gibrid
            equal(per_paper, s.loc[per_paper.index])
            tab = 'TABL_3_5.csv' if period == 'T2019' else 'TABL_3_6.csv'
            label = dict(full='2017–2025', T2019='тест 2019', full2026='2017–03.02.2026')[period]
            period_label = label
            for_rank = ranking.query("period == @period and h == @h")
            equal(for_rank.m17_gibrid, np.full(len(for_rank), qlike))
            equal(for_rank.m17_ryad-qlike,for_rank.raznost)
            np.testing.assert_array_equal(for_rank.gibrid_ustupaet,for_rank.raznost < 0)
            model_table = pd.read_csv(d / tab)
            t = model_table.query("period == @label and model == 'Гибрид'").iloc[0]
            names = [f'{m} h={h}' for m in ('QLIKE','RMSE ×10⁴','MAE ×10⁴','n')]
            equal([qlike,rmse,mae,len(r)], t[names].to_numpy(dtype=float))
            if period != 'T2019':
                for metric, value in [('QLIKE',qlike),('RMSE ×10⁴',rmse),('MAE ×10⁴',mae)]:
                    name = f'{metric} Гибрид'
                    t = tabl38.query("period == @label and stroka == @name")
                    equal(value, t[f'h = {h} день'].iloc[0])
            pool, section = {'T2019':('polnyj','t2019'),'full':('polnyj','2017_2025'),'full2026':('urezannyj','2017_2026')}[period]
            t = horizons.query("h == @h and pul == @pool and srez == @section and ryad == 'gibrid'").iloc[0]
            equal([qlike,len(r)], [t.m17,t.n_strok])

            panels = ('full','Y2026') if period == 'full2026' else (period,)
            for rank_period in ((period,'full_bez2022') if period == 'full' else (period,)):
                checked = ranking.query("period == @rank_period and h == @h")
                rank_cols = sorted({col for names_ in checked.stolbcy for col in names_.split('+')})
                component_rows = pd.concat([pd.read_parquet(base/'panel_r7'/f'PANEL_R7_{p}_h{h}.parquet',
                    columns=['ticker','date',*rank_cols]) for p in panels])
                merged = r.merge(component_rows,on=['ticker','date'],validate='one_to_one')
                if rank_period == 'full_bez2022':
                    merged = merged[merged.date.dt.year != 2022]
                for ranked in checked.itertuples():
                    forecasts = merged[ranked.stolbcy.split('+')].to_numpy()
                    ratio = merged.rv.to_numpy()[:,None]/forecasts
                    indiv = (ratio-1-np.log(ratio)).mean(axis=1)
                    score = pd.Series(indiv,index=merged.index).groupby(merged.ticker).mean().mean()
                    equal(score,ranked.m17_ryad)
            for component, label in [('harj','HAR-J'),('xgb','XGBoost'),('lgbm','LightGBM')]:
                columns = ['f_lgbm_z42','f_lgbm_z43','f_lgbm_z44'] if component == 'lgbm' and h == 5 else [f'f_{component}']
                s = pd.concat([pd.read_parquet(base/'panel_r7'/f'PANEL_R7_{p}_h{h}.parquet', columns=['ticker','date',*columns]) for p in panels])
                x = r.merge(s,on=['ticker','date'],validate='one_to_one')
                equal(len(x), len(r))
                forecast = x[columns].to_numpy()
                ratio = x.rv.to_numpy()[:,None]/forecast
                x['loss_component'] = (ratio-1-np.log(ratio)).mean(axis=1)
                x['delta'] = x.loss_component-x.q
                err = x.rv.to_numpy()[:,None]-forecast
                v = (x.groupby('ticker').loss_component.mean().mean(),
                     sqrt(np.mean(err**2))*1e4, np.mean(abs(err))*1e4)
                tabrow = model_table.query("period == @period_label and model == @label").iloc[0]
                equal([*v,len(x)],tabrow[names].to_numpy(dtype=float))
                if period != 'T2019':
                    for key,value in zip(('QLIKE','RMSE ×10⁴','MAE ×10⁴'),v):
                        rr = tabl38[
                            (tabl38.period == period_label) & (tabl38.stroka == f'{key} {label}')]
                        equal(value,rr[f'h = {h} день'].iloc[0])
                options = (period,'full_bez2022') if period == 'full' else (period,)
                for per in options:
                    part = x[x.date.dt.year != 2022] if per == 'full_bez2022' else x
                    t = dm.query('period == @per and h == @h and protiv == @label').iloc[0]
                    equal(dm_stats(part,h),[t.raznost,t.dm,t.p2])

    z = pd.read_csv('docs/plany/gibrid/krug_28/ZNACH.csv').query("pravilo == 'G28a' and period != 'extended'")
    got_p = dm.query("protiv == 'HAR-J'")[['period','h','p2']]
    aligned = z.merge(got_p,on=['period','h'],validate='one_to_one',suffixes=('_round','_packet'))
    equal(aligned.p2_round,aligned.p2_packet)
    equal(holm(z.p2.to_numpy()),z.p2_holm9)
    z = z.query("period == 'full'")
    equal(holm(z.p2.to_numpy()),z.p2_holm3)
    print(model, {p:[float(round(scores[p,h],9)) for h in (1,5,22)] for p in periods})



def check_dividend(sources_only=False):
    d = Path('docs/plany/gibrid')
    export = base/'krug_28'
    periods = ('full','T2019','pul2026_2017_2025','Y2026')
    hits = pd.read_csv(d/'krug_28/EVENTS.csv', parse_dates=['date','tp','R','X','rek_publ'])
    all_preds = {}
    all_hits = {}
    total = 0
    for p in periods:
        read = lambda k,n,h: pd.read_parquet(base/f'krug_{k}'/f'{n}_{p}_h{h}.parquet').sort_values(['ticker','date']).reset_index(drop=True)
        for h in (1,5,22):
            hybrid, f0, g21 = read(28,'G28',h), read(25,'G25a',h), read(21,'G21',h)
            keys = ['ticker','date','tp','rv']
            pd.testing.assert_frame_equal(hybrid[keys],f0[keys])
            pd.testing.assert_frame_equal(hybrid[keys],g21[keys])
            dates(hybrid)
            if h != 22:
                equal(hybrid.f, f0.f)
                equal(hybrid.f, g21.f)
                continue
            g21r = read(21,'G21r',h)
            pd.testing.assert_frame_equal(g21r[keys],g21[keys])
            term = np.maximum(0,np.asarray(g21r.f-g21.f))
            equal(hybrid.f, f0.f + term)
            equal(hybrid.f-f0.f, term)
            hweights = hybrid.assign(term=term, base=f0.f)
            all_preds[p] = hweights
            e = hits[hits.period == p]
            all_hits[p] = e
            assert ((e.rek_publ <= e.R) & (e.R <= e.date) & (e.date < e.X)).all()
            active = hweights[hweights.term > 0].merge(
                e[['ticker','date','tp','T']].drop_duplicates(),
                on=['ticker','date','tp'], how='left', validate='one_to_one')
            equal(active.term,active['T'])
            assert len(active) == len(e[['ticker','date','tp']].drop_duplicates())
            total += len(active)
    full, t19, legacy, upto = (all_preds[p] for p in periods)
    combined = pd.concat([legacy,upto],ignore_index=True)
    if not sources_only:
        for h in (1,5,22):
            expected = pd.concat([pd.read_parquet(export/f'G28_{p}_h{h}.parquet') for p in ('pul2026_2017_2025','Y2026')])
            saved = pd.read_parquet(base/'paket/G28'/f'UREZ_G28_h{h}.parquet')
            alignment = expected.merge(saved, on=['ticker','date','tp'], validate='one_to_one')
            equal(len(alignment),len(expected))
            equal(alignment.f_x,alignment.f_y)
    pack = None if sources_only else pd.read_csv(d/'paket/G28/VKLAD_KOMPONENT.csv')
    for section, rows in (
        ('full',full),('full_bez2022',full[full.date.dt.year != 2022]),
        ('T2019', t19), ('full2026',combined), ('2026_yan_fev',upto),
    ):
        def loss(f):
            v = rows.rv / f
            return v - 1 - np.log(v)
        q0, q = loss(rows.base), loss(rows.f)
        delta = (q0-q).groupby(rows.ticker).mean().mean()
        keys = ['ticker','date','tp']
        e = {'full':all_hits['full'],'full_bez2022':all_hits['full'],
             'T2019':all_hits['T2019'],'2026_yan_fev':all_hits['Y2026'],
             'full2026':pd.concat([all_hits['pul2026_2017_2025'],all_hits['Y2026']])}[section]
        weighted = rows[keys].assign(value=(q0-q)/rows.groupby('ticker').ticker.transform('size')/17)
        allocation = e.merge(weighted,on=keys,how='inner',validate='many_to_one')
        allocation['share'] = allocation.value / allocation.groupby(keys).category.transform('size')
        totals = allocation.groupby('category').share.sum()
        equal(totals.sum(),delta)
        label = 'Др'
        if pack is not None:
            got = pack.query('period == @section and h == 22 and imya == @label').iloc[0]
            equal([q0.groupby(rows.ticker).mean().mean(), q.groupby(rows.ticker).mean().mean(), delta],
                  [got.m17_bez,got.m17_cepochki,got.prirashchenie])
            pp = pack.query('period == @section and h == 22').set_index('imya')
            equal(pp.loc[['Др: помеченные строки','Др: пересчёт оценок'],'prirashchenie'],[delta,0])
            tags = {'утверждена':'утверждённые','изменена':'изменённые','отклонена':'отклонённые','перенесена':'перенесённые'}
            for tag, header in tags.items():
                equal(pp.loc[f'Др: {header}','prirashchenie'],totals.get(tag,0))
            equal(pp.loc['Др: неутверждённые, перенесённые и изменённые (все)','prirashchenie'],delta-totals.get('утверждена',0))
        print('Др',section,'rows:',sum(rows.term > 0),'delta:',format(delta,'.12g'))
    print('Рекомендации и доступность сверены на',total,'строках')


def check_weights_and_appendix():
    d = Path('docs/plany/gibrid/paket/G28')
    w = pd.read_csv(d/'VESA_VO_VREMENI.csv')
    assert set(w.period) == {'full','T2019','Y2026'}
    assert not (w.query("h == 22 and razdel == 'ves_pravila'").komponenta == 'f_lgbm').any()
    weights = w.query("razdel == 'ves_pravila'")
    s = weights.groupby(['period','h','klyuch','imya']).znachenie.sum()
    keep = s.index.get_level_values('imya') != 'P3'
    equal(s[keep], np.ones(keep.sum()))
    assert np.min(s[~keep]) > 0
    v = pd.read_csv(d/'VKLAD_KOMPONENT.csv')
    equal(v.m17_bez-v.m17_cepochki,v.prirashchenie)
    for name in ('VKLAD_OG_SH.csv','PRILOZHENIE.md','M17_PO_RYADAM.csv','OTCHET_PAKET.md'):
        assert (d/name).stat().st_size > 0
    for p in ('SDVIG_G28.csv','SHA256SUMS.txt'):
        assert (base/'paket/G28'/p).stat().st_size > 0
    import hashlib
    for reference, root in (
        (base/'paket/G28/SHA256SUMS.txt',base/'paket/G28'),
        (base/'paket/G28/vhod/SOURCE_SHA256SUMS.txt',base),
    ):
        for ln in reference.read_text().splitlines():
            expected,name = ln.split()
            assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected
    print('Веса:',len(s),'групп; P3:',s[~keep].min(),s[~keep].max(),'; вклад:',len(v),'строк')


def check_sources_metrics():
    rz = pd.read_csv('docs/plany/gibrid/krug_28/REZ.csv').query("pravilo == 'G28a'")
    zm = pd.read_csv('docs/plany/gibrid/krug_28/ZNACH.csv').query("pravilo == 'G28a'")
    for h in (1,5,22):
        def read(period):
            return pd.read_parquet(base/'krug_28'/f'G28_{period}_h{h}.parquet')
        full = read('full')
        t19 = read('T2019')
        extended = pd.concat([read('pul2026_2017_2025'),read('Y2026')])
        panels = {p:pd.read_parquet(base/'panel_r7'/f'PANEL_R7_{p}_h{h}.parquet', columns=['ticker','date','f_harj']) for p in ('full','T2019','Y2026')}
        for period, r, panel in (
            ('full',full,panels['full']),
            ('full_bez2022',full[full.date.dt.year != 2022],panels['full']),
            ('T2019',t19,panels['T2019']),
            ('extended',extended,pd.concat([panels['full'],panels['Y2026']])),
        ):
            qv = r.rv / r.f
            q = qv - 1 - np.log(qv)
            m17 = q.groupby(r.ticker).mean().mean()
            result = rz.query('period == @period and h == @h')
            if len(result): equal(m17,result.iloc[0].m17)
            x = r.assign(q=q).merge(panel,on=['ticker','date'],validate='one_to_one')
            equal(len(x),len(r))
            v = x.rv/x.f_harj
            x['delta'] = v - 1 - np.log(v) - x.q
            dm = dm_stats(x,h)
            output = zm.query('period == @period and h == @h').iloc[0]
            equal(dm,[output.m17_harj-output.m17_pravilo,output.dm,output.p2])
            print('series',h,period,'m17',round(m17,9),'p',format(dm[-1],'.12g'))


if __import__('sys').argv[1:] == ['--sources']:
    check_dividend(sources_only=True)
    check_sources_metrics()
else:
    audit('G28')
    check_dividend()
    check_weights_and_appendix()
print(f'{checks} checks; max absolute difference {max_diff:.3g}; max dates forecast {max_date:%Y-%m-%d}, target {max_tp:%Y-%m-%d}')
