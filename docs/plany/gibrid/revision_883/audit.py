"""Reconcile published summaries only. No estimator, target panel, raw or held-out files."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import io
import json
import re
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LAST = ROOT/'series_844_883/results'
DESC = ROOT/'individualization_20261217/h152_dev2018_descriptive'
H = [1, 5, 22]
F = np.array([.292, .469, .678])
T = np.array([.207, .293, .310])
audit = []
index = {n: dict(round=n, source='', scope='', note='', mechanism='', attempts='', ledger='', distinct_in_round='',
                 flags='', local_yes='') for n in range(1, 884)}


def need(ok, what):
    if not ok:
        raise ValueError(what)


def csvrows(f):
    with (ROOT/f).open(encoding='utf8') as file:
        return list(csv.DictReader(file))


def table(title, cols, rows):
    audit.extend(['## '+title, '', '| '+' | '.join(cols.split()).replace('_',' ')+' |',
                  '|'+ '---|'*len(cols.split())])
    for row in rows:
        need(len(row) == len(cols.split()), row)
        audit.append('| '+' | '.join(str(x) for x in row)+' |')
    audit.append('')


def source(n, path, scope, note):
    need((ROOT/path).is_file() and not index[n]['source'], (n, path))
    index[n].update(source=path, scope=scope, note=note.strip())


def read_panel():
    log = pd.read_csv(ROOT/'POPYTKI.csv')
    need(list(log.nomer) == list(range(1, 24148)), 'attempt IDs')
    reports = {int(r['n']):r for r in csvrows('review_500/arch/inventory.csv')}
    for k, group in log.groupby('krug'):
        if k <= 500:
            need(len(group) == int(reports[k]['attempts']), k)
        path = reports[k]['report'] if k <= 500 else f'krug_{k}/OTCHET.md'
        scope = 'разные протоколы' if k < 150 else ('граница' if k == 501 else 'сводка QLIKE')
        note = group.iloc[0].pometka if k<=149 else group.iloc[-1].pometka
        source(k, path, scope, note)
        index[k]['attempts'] = len(group)
    groups = []
    for lo, hi in [(1,35),(36,59),(60,149),(150,500),(501,501),(502,590)]:
        sub = log[log.krug.between(lo,hi)]
        groups.append([f'{lo}–{hi}' if lo != hi else str(lo), len(sub), sub.groupby(['krug','pravilo']).ngroups,
                       *(int((sub.period == s).sum()) for s in ('full','T2019'))])
    table('Строки журнала по этапам', 'Круги Строки Пар_круг×правило full 2019', groups)
    early = log[log.krug.between(36,149) & (log.period=='T2019')]
    hits = early[early.m17 <= early.gorizont.map(dict(zip(H,T)))]
    need(set(hits.krug)=={54,57,58,59,90,92},'early exceptions')
    for n in (54,57,58,59,90,91,92):
        index[n]['scope']='диагностическая граница'
    audit.append(f'В кругах 36–149 порога 2019 достигли {len(hits)} из {len(early)} строк. '
                 'Все относятся к диагностическим границам кругов 54, 57–59, 90 и 92.\n')
    m = log[(log.krug >= 150) & (log.krug != 501)].rename(columns={'krug':'n','gorizont':'h'})
    keys = ['n','pravilo','period','h']
    m = m.drop_duplicates(keys, keep='last').set_index(keys).m17.sort_index()
    old = pd.read_csv(ROOT/'review_500/arch/long.csv').set_index(keys).m17.sort_index()
    need(len(old)==12636 and old.equals(m.loc[150:500]), 'final versions 150–500')
    dm = {}
    for n in sorted(set(m.index.get_level_values('n'))):
        # Check the two reported periods against the final per-round publication as well.
        result = {(row['pravilo'], row['period'], int(row['h'])): float(row['m17'])
                  for row in csvrows(f'krug_{n}/REZ.csv') if row['period'] in ('full','T2019')}
        need(len(result)==18, ('publication', n))
        for key, value in result.items():
            need(abs(m.loc[(n,)+key]-value)<1e-12, (n,key))
        for row in csvrows(f'krug_{n}/DM_BENCHMARKS.csv'):
            if row['period']=='full' and row['benchmark']=='harj':
                key = (n,row['pravilo'],int(row['h']))
                need(key not in dm, key)
                dm[key] = [float(row[z]) for z in ('p2','p2_holm3_harj','p2_holm9','dm')]
    wide = m.unstack(['period','h'])
    need(wide.shape==(1320,12) and len(dm)==3960 and wide.notna().all().all(), 'panel')
    stats = np.array([[dm[k+(h,)] for h in H] for k in wide.index])
    x = wide['full'][H].to_numpy()
    y = wide['T2019'][H].to_numpy()
    z = wide['full_bez2022'][H].to_numpy()
    i = wide.index.get_loc((152,'H152_P22'))
    passed = (stats[:,:,0] < .01) & (stats[:,:,3]>0)
    need(((x[i]<=F) & passed[i]).tolist()==[True,False,False] and (y[i]>T).all(), 'H152')
    table('H152_P22 и запас до цели', 'h full Запас 2019 Дефицит DM p Холм3 Холм9', [
        [h,*[f'{v:.6f}' for v in [x[i,j],F[j]-x[i,j],y[i,j],y[i,j]-T[j],stats[i,j,3],*stats[i,j,:3]]]]
        for j,h in enumerate(H)])
    summary, spread, stability = [], [], []
    for lo,hi in [(150,500),(502,590),(150,590)]:
        g = wide.index.get_level_values('n').to_series().between(lo, hi).to_numpy()
        six = np.column_stack([x[g],y[g]])
        name = f'{lo}–{hi}' if (lo,hi)!=(150,590) else 'вместе'
        summary.append([name,len(six),len(np.unique(six,axis=0)),
                        (x[g]<=F).all(1).sum(),(y[g]<=T).any(1).sum(),passed[g].all(1).sum(),
                        ((x[g]<=F)&(y[g]<=T)&passed[g]).any(1).sum()])
        for j,h in enumerate(H):
            q = y[g,j]
            spread.append([name,h,(x[g,j]<=F[j]).sum(),passed[g,j].sum(),
                           ((x[g,j]<=F[j]) & passed[g,j]).sum(),
                           *[f'{v:.6f}' for v in [q.min(),*np.quantile(q,[.25,.5,.75]),q.min()-T[j]]]])
            a,b,c = x[g,j]-x[i,j],y[g,j]-y[i,j],z[g,j]-z[i,j]
            stability.append([name,h,(a < -1e-12).sum(),(b < -1e-12).sum(),
                              ((a < -1e-12)&(b < -1e-12)).sum(),
                              ((a < -1e-12)&(c < -1e-12)).sum(),
                              ((a < -1e-12)&(c > 1e-12)).sum(),
                              f'{np.quantile(q,.75)-np.quantile(q,.25):.6f}'])
    joint = ((x<x[i]-1e-12)&(y<y[i]-1e-12)).all(axis=1)
    audit.append(f'Строгое снижение всех шести потерь к H152_P22 наблюдается у {joint.sum()} '
                 f'формул. Номера кругов {", ".join(map(str, sorted(set(n for n, _ in wide.index[joint]))))}.\n')
    table('Последние версии без 501', 'Круги Формул Разных_шестёрок full3 2019_хоть_одна DM3 Закрыт_хоть_один_h',summary)
    table('Распределение 2019 и число выполненных условий full',
          'Круги h full_QLIKE full_DM full_оба min2019 Q25 Медиана Q75 min−цель',spread)
    table('Число улучшений против H152_P22, порог 10⁻¹²',
          'Круги h full 2019 Оба full_и_без2022 full_но_хуже_без2022 IQR2019', stability)


def register():
    special = {824:'deep_824/ANALIZ_CODEX.md',829:'source_next_829.md',
               830:'deep_830/TECHNICAL_STOP_HORIZON.md',840:'deep_840_A1/ANALIZ.md',
               842:'deep_842/data/ANALIZ.md',843:'prospective_843/REVIEW_AND_EXECUTION_BOUNDARY.md'}
    for n in range(591,844):
        path = special.get(n, f'deep_{n}/ANALIZ.md')
        scope = {829:'проект источника',830:'техническая остановка',843:'отдельный проект LATE'}.get(n,'разработка')
        source(n,path,scope,(ROOT/path).read_text().splitlines()[0].strip('# '))
    for line in (LAST.parent/'KRUGI.md').read_text().splitlines():
        found = re.match(r'^### (\d{3})\. (.+)',line)
        if found:
            source(int(found[1]),'series_844_883/KRUGI.md','разработка',found[2])
    for r in csvrows('g006/knowledge/MECHANISMS.csv'):
        if re.fullmatch(r'\d{3}(?: [RA]1)?', r['rounds']):
            n = int(r['rounds'][:3])
            index[n]['mechanism'] = (index[n]['mechanism']+' '+r['id']).strip()
    for r in csvrows('g006/reserve/inventory.csv'):
        n = int(r['n'])
        need(index[n]['mechanism'] in ('',r['family']),n)
        index[n]['mechanism'] = r['family']
    need(set(index)==set(range(1,884)) and all(r['source'] for r in index.values()),'round missing')


def common_scores(signatures, seen, anchors):
    # A row is a vector of 54 issued arrays. Condense exactly equal vectors before comparing scores.
    ordered = list(next(iter(signatures)))
    keys = [k for k,_ in ordered]
    need(all([k for k,_ in sig]==keys for sig in signatures),'common schedule')
    def matrix(sig):
        return [seen[k+(digest,)][0] for k,digest in sig]
    losses = np.array([matrix(sig) for sig in signatures])
    expected = {(tag,b,str(h)) for tag,end in [('full',2016),('T2019',2018)]
                for b in [str(end)]+[f'{y}Q{q}' for y in range(2015,end) for q in range(1,5)] for h in H}
    need(set(keys)==expected and np.isfinite(losses).all() and len(keys)==54,'54-block losses')
    comparison, gates = [], []
    for name in ['B','XP','L_J']:
        baseline = np.array(matrix(anchors[name]))
        diff = losses-baseline
        # Scores retain full precision. Strict threshold avoids float ties.
        win = diff < -1e-10
        passed = []
        for h in H:
            early, late = (keys.index((b,y,str(h))) for b,y in [('full','2016'),('T2019','2018')])
            a,b = win[:,early],win[:,late]
            quarters = [win[:,[k[0]==tag and 'Q' in k[1] and k[2]==str(h) for k in keys]].sum(1)
                        for tag in ['full','T2019']]
            solid = a&b&(quarters[0]>=3)&(quarters[1]>=9)
            comparison.append([name,h,a.sum(),b.sum(),(a&b).sum(),solid.sum()])
            passed.append([a,b,solid])
        q = np.array(passed)
        gates.append([name,*q.all(0).sum(1)[:2],q[:,:2].all((0,1)).sum(),q[:,2].all(0).sum()])
    table(f'Архив разработки. Различных наборов по 54 блока {len(signatures)}',
          'Опора h Лучше16 Лучше18 Оба Оба_и_кварталы',comparison)
    table('Преимущество по QLIKE сразу на трёх h',
          'Опора Все16 Все18 Оба Оба_и_кварталы',gates)
    # Group solely by the two annual releases, allowing arbitrary quarterly differences.
    rows = []
    for h in H:
        idx = [j for j,k in enumerate(keys) if 'Q' not in k[1] and k[2]==str(h)]
        need(len(idx)==2,'outer years')
        pairs = {tuple(sig[j] for j in idx) for sig in signatures}
        for name in ('XP','L_J'):
            a = tuple(anchors[name][j] for j in idx)
            baseline = np.array(matrix(a))
            delta = np.array([matrix(p) for p in sorted(pairs)])-baseline
            wins = delta < -1e-10
            rows.append([name,h,len(pairs),wins[:,1].sum(),wins[:,0].sum(),wins.all(1).sum()])
            need(keys[idx[0]][1]=='2018' and keys[idx[1]][1]=='2016','order')
    table('Повторная группировка только по двум внешним хешам для каждого h',
          'Опора h Различных_пар Лучше16 Лучше18 Оба',rows)


def archive():
    # Compare only records on the same release key. Never merge across clocks or horizons.
    seen, signatures = {}, Counter()
    anchors, sizes = {}, {}
    stage, flags = [], {}
    for lo,hi in [(591,699),(700,829),(831,842),(844,883)]:
        before = len(seen)
        rows = repeats = within = complete = books = 0
        for n in range(lo,hi+1):
            folder = ROOT/f'early_{n}'
            if n in (831,835,836,837,838,839):
                folder = ROOT/f'deep_{n}'
            if n>=840:
                folder = {840:ROOT/'deep_840_A1/data',841:ROOT/'deep_841/data',
                          842:ROOT/'deep_842/data_polish2'}.get(n,LAST)
            decisions = folder/'decision.csv'
            if decisions.exists():
                decisions = csvrows(decisions)
                if n>=844:
                    decisions = [r for r in decisions if int(r['round'])==n]
                if decisions and 'passed' in decisions[0]:
                    counts = Counter(str(r['passed']).lower() for r in decisions)
                    need(set(counts)<=set(('false','0','true','1')),n)
                    yes = counts['1'] + counts['true']
                    index[n].update(flags=len(decisions), local_yes=yes)
                    if yes:
                        flags[n]=[n,len(decisions),yes]
            ledger = folder/'ledger.csv'
            if not ledger.exists():
                continue
            if n==844:
                latest=defaultdict(list)
                for r in csvrows(ledger):
                    latest[int(r['round'])].append(r)
                lock = json.loads((LAST/'FORECAST_LOCK.json').read_text())
            data = latest[n] if n>=844 else csvrows(ledger)
            if not {'loss','rmse','mae','branch','block','h','rule','sha256','n'}<=data[0].keys() and n<844:
                continue
            unique, grid = set(), defaultdict(dict)
            for r in data:
                key = (r['branch'],r['block'],r['h'])
                rule = r.get('rule',str(n))
                digest = r['sha256'] if n<844 else lock['_'.join(key)]['forecasts'][rule]
                need(re.fullmatch('[a-f0-9]{64}',digest) and key not in grid[rule], (n,rule,key))
                fingerprint = key+(digest,)
                values = tuple(float(r[k]) for k in ('loss','rmse','mae','n'))
                need(sizes.setdefault(key,values[3]) == values[3], ('mask size',n,key))
                if fingerprint in seen:
                    need(all(abs(a-b)<1.1e-11 for a,b in zip(values,seen[fingerprint])), (n,rule,key))
                    within += int(fingerprint in unique)
                    repeats += 1
                seen[fingerprint]=values
                unique.add(fingerprint)
                grid[rule][key]=digest
            for rule,values in grid.items():
                if rule in ('B','XP','L_J'):
                    anchor = tuple(sorted(values.items()))
                    need(anchors.setdefault(rule,anchor)==anchor,(rule,n))
                need(len(values)==54, (n,len(values)))
                signatures[tuple(sorted(values.items()))]+=1
                complete+=1
            index[n].update(ledger=len(data),distinct_in_round=len(unique))
            books+=1
            rows+=len(data)
        stage.append([f'{lo}–{hi}',books,complete,rows,len(seen)-before,repeats,within])
    table('Круги с сопоставимым журналом из 54 блоков', 'Круги Журналов Наборов Строк Новых_ключей Повторов Из_них_внутри',stage)
    audit.append(f'Наборов с 54 хешами {sum(signatures.values())}, различных {len(signatures)}. '
                 f'Ключей блока с хешем {len(seen)}. Вне стандартного формата совпадения не искали.\n')
    common_scores(signatures, seen, anchors)
    table('Локальные положительные флаги разных типов', 'Круг Строк Положительных',flags.values())


def receipts():
    chain = [ROOT/'deep_841/ATTEMPT_COUNT.json', DESC/'RECEIPT.json',
             ROOT/'deep_842/data_polish2/QUALITY_RECEIPT.json', LAST/'RECEIPT.json']
    after = 227246
    for f in chain:
        r = json.loads(f.read_text())
        need(r.get('previous',r.get('counter_before'))==after, f)
        after = r.get('total',r.get('counter_after'))
        for name,digest in r.get('outputs',r.get('outputs_sha256',r.get('output_sha256',{}))).items():
            need(hashlib.sha256((f.parent/name).read_bytes()).hexdigest()==digest, name)
    need(after==232109 and r['final_panels_read']==0, 'counter')


def inspect_dm():
    rows = []
    for r in csvrows('g006/significance/r152/summary.csv'):
        if r['rule']!='H152_P22' or r['period']!='full':
            continue
        z = float(r['dm'])
        multiple = 2.5758293035489004/z
        rows.append([r['h'],r['positive_years'],r['positive_tickers'],r['p_boot'],
                     f"{100*float(r['max_share']):.2f}",f'{multiple:.3f}',f'{1/multiple**2:.3f}'])
    table('Статистика H152. Отношения на границе двустороннего порога 1% при том же T',
          'h Лет+ Имён+ p_блок Максимум_% Среднее× Дисперсия×', rows)


def transfer():
    d = pd.read_csv(LAST/'diagnostics.csv')
    t = pd.read_csv(LAST/'tasks.csv')
    z = pd.read_csv(LAST/'ledger.csv')
    dec = pd.read_csv(LAST/'decision.csv')
    need((len(d),len(t),len(z),len(dec))==(240,4080,2160,240),'last grid')
    key = ['round','branch','h']
    paired = d.set_index(key).sort_index()
    np.testing.assert_allclose(paired.delta, t.groupby(key).delta.mean(), atol=1e-12)
    np.testing.assert_allclose(paired.delta, paired.profile+paired.level, atol=1e-12)
    np.testing.assert_allclose(paired.delta, paired.low+paired.middle+paired['tail'], atol=1e-12)
    outer = z[~z.block.str.contains('Q')].set_index(key).sort_index()
    np.testing.assert_allclose(paired.delta, outer.delta, atol=1e-12)
    warm = z[z.block.str.contains('Q')].groupby(key)
    np.testing.assert_array_equal(warm.win.sum(), dec.set_index(key).sort_index().quarters)
    drift, gates, names, ratios, ranks = [], [], [], [], []
    for h in H:
        annual = d[d.h==h].pivot(index='round', columns='block',
                                 values=['delta','level','profile','low','middle','tail'])
        prior = warm.delta.mean().reset_index()
        lead = prior[prior.h==h].pivot(index='round',columns='branch',values='delta')
        def rho(a,b):
            return f'{a.rank().corr(b.rank()):.3f}'
        change = annual.xs(2018,level=1,axis=1)-annual.xs(2016,level=1,axis=1)
        cols = ['delta','level','profile','low','middle','tail']
        drift.append([h, (change.delta>0).sum(), (change.level>0).sum(),
                      (change.profile<0).sum(), *[f'{change[c].mean():+.6f}' for c in cols]])
        ranks.append([h, rho(annual.delta[2016],annual.delta[2018]),
                      rho(lead.full,annual.delta[2016]),rho(lead.T2019,annual.delta[2018]),
                      ((annual.delta[2016]<0)&(annual.delta[2018]<0)).sum()])
        for yr,b in [(2016,'full'),(2018,'T2019')]:
            a = d[(d.h==h)&(d.block==yr)]
            v = dec[(dec.h==h)&(dec.branch==b)]
            ext = outer.loc[(slice(None),b,h),:]
            gates.append([yr,h,(a.delta<0).sum(),int(ext.q_ok.sum()),int(v.outer.sum()),
                          int((v.quarters*4>=3*v.total).sum()),int(v.quarters.max()),int(v.breadth.max()),
                          int((a.better_lj>=9).sum()),int(((a.delta<0)&(a.rest5<0)&(a.rest3_names<0)).sum())])
            w = t[(t.h==h)&(t.block==yr)].pivot(index='round',columns='ticker',values='delta')
            matrix = w.to_numpy()
            norm = np.linalg.norm(matrix,axis=1)
            need((norm>0).all() and w.shape==(40,17),'directions')
            matrix = matrix/norm[:,None]
            ratio = np.linalg.svd(matrix,compute_uv=False)**2/40
            ratios.append([yr,h,*(f'{val:.3f}' for val in [ratio[0],ratio[:3].sum(),1/(ratio@ratio)])])
    table('Перенос 844–883. Изменение Δ к L_J между 2016 и 2018, среднее по 40 правилам',
          'h Хуже Уровень_хуже Профиль_лучше Δ Уровень Профиль r≤1 1<r≤2 r>2',drift)
    table('Ранги Δ, корреляция Спирмена по 40 правилам',
          'h Год16↔18 Кварталы↔16 Кварталы↔18 Лучше_LJ_оба',ranks)
    table('Отдельные проверки 844–883. По 40 правил на строку',
          'Год h Лучше_LJ Лучше_25 Год_целиком Прошли_кварталы Макс_кв Макс_имён25 ≥9_лучше_LJ Устойчивый_знак',gates)
    table('Сходство сдвигов потерь по 17 бумагам, без центрирования',
          'Год h Доля1 Доля1–3 Эффективный_ранг',ratios)
    mixture = pd.read_csv(ROOT/'deep_842/data_polish2/ledger.csv')
    anchor = mixture.pivot(index=['branch','block','h'],columns='rule',values='loss')
    relative, episodes = [], []
    for h in H:
        annual = d[d.h==h].pivot(index='round', columns='block', values='delta')
        shift = annual[2018]-annual[2016]
        def contrast(branch,year):
            v = anchor.loc[(branch,str(year),h)]
            return float(v.L_J-v.XP)
        old,new = contrast('full',2016),contrast('T2019',2018)
        xp_shift = shift+new-old
        relative.append([h,*[f'{v:+.6f}' for v in (old,new,shift.mean(),xp_shift.mean())],
                         (xp_shift>0).sum(),(annual[2018]+new<0).sum()])
        b = d[(d.h==h)&(d.block==2018)]
        episodes.append([h,(2*b.better_days>b.days).sum(),(b.worst_day=='2018-04-09').sum(),
                         ((b.delta-b.worst_delta)>0).sum(),(b.low<0).sum(),(b['tail']<0).sum(),
                         *[f'{b[c].mean():+.6f}' for c in ('low','middle','tail','delta')]])
    table('Смена опоры. Среднее изменение относительной потери 844–883',
          'h LJ−XP16 LJ−XP18 Изменение_к_LJ Изменение_к_XP Хуже_к_XP Лучше_XP18',relative)
    table('Распределение ущерба в 2018. По 40 правил на горизонт',
          'h Больше_половины_дней Худший_09.04 Ущерб_помимо_худшего Выигрыш_низ Выигрыш_хвост Низ Середина Хвост Итого',episodes)
    return t


def per_stock(t):
    x = pd.read_csv(DESC/'per51.csv').set_index(['h','ticker']).sort_index()
    g = pd.read_csv(ROOT/'deep_842/data_polish2/groups.csv')
    base = g[(g.axis=='ticker') & (g.block==2018)].pivot(index=['h','key'],columns='rule',values='dq')
    base.index.names = ['h','ticker']
    need(len(x)==len(base)==51 and base.index.equals(x.index),'ticker grid')
    old = pd.read_csv(ROOT/'deep_842/data_polish2/ledger.csv')
    for h in H:
        ref = old[(old.h==h)&(old.block=='2018')].set_index('rule').loss
        np.testing.assert_allclose(base.loc[h].sum().sort_index(),(ref-ref['B']).sort_index(),atol=1e-12)
    dj = pd.read_csv(ROOT/'deep_842/data/tasks_outer.csv')
    dj = dj[(dj.contrast=='DYNJ_LJ')&(dj.block==2018)].set_index(['h','ticker'])
    np.testing.assert_allclose(17*(base.DYN842_J-base.L_J),dj.ordinary_delta.reindex(x.index),atol=1e-12)
    out = pd.DataFrame(index=x.index)
    out['H152_QLIKE'] = x.qlike
    out['Y/H152'] = x.mean_ratio
    out['резерв_константы'] = x.constant_oracle_gain
    out['842J−LJ'] = 17*(base.DYN842_J-base.L_J)
    for yr in [2016,2018]:
        a = t[t.block==yr].pivot(index=['h','ticker'],columns='round',values='delta')
        out[f'побед{yr}'] = (a<0).sum(axis=1)
        out[f'медиана{yr}'] = a.median(axis=1)
        if yr==2016:
            first = a
        else:
            out['оба_года'] = ((a<0)&(first<0)).sum(axis=1)
            for k in (877,880,882):
                out[str(k)] = a[k]
    need(out.notna().all().all(),'per stock')
    ref = pd.read_csv(DESC/'summary.csv').set_index('h')
    np.testing.assert_allclose(out.H152_QLIKE.groupby('h').mean(),ref.m17_qlike,atol=1e-12)
    table('51 задача. Показатели H152 и 842J относятся к 2018. Победы считаются к L_J',
          'h Код H152_QLIKE Y/H152 резерв_константы 842J−LJ побед16 медиана16 побед18 медиана18 оба 877 880 882',
          [[h,name,*[str(v) if isinstance(v,int) else f'{v:.6f}' for v in values]]
           for (h,name),*values in out.itertuples(name=None)])
    table('Устойчивость локального выигрыша 844–883',
          'h Имён_большинство16 Имён_большинство18 Ноль_побед18 Пар_оба_года Всего_пар',[
              [h,(a['побед2016']>20).sum(),(a['побед2018']>20).sum(),
               (a['побед2018']==0).sum(),a['оба_года'].sum(),len(a)*40] for h,a in out.groupby('h')])


def main():
    need(sys.argv[1:] in ([],['--write']), 'usage: audit.py [--write]')
    receipts()
    read_panel()
    register()
    archive()
    inspect_dm()
    per_stock(transfer())
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer,fieldnames=index[1],lineterminator='\n')
    writer.writeheader()
    writer.writerows(index.values())
    results = {'rounds.csv':buffer.getvalue(), 'tables.md':'# Сверка после 883\n\n'+'\n'.join(audit)}
    for filename, body in results.items():
        if filename.endswith('.md'):
            body=body.rstrip()+'\n'
        path = HERE/filename
        if '--write' in sys.argv:
            path.write_text(body,encoding='utf8')
        else:
            need(path.read_bytes()==body.encode(),filename)
    print('PASS 883 source links, 1320 published variants, 51 tasks, 2160 DEV rows, counter unchanged')


if __name__=='__main__':
    main()
