"""Independent558–560 bookkeeping/early audit. Published aggregates only.
Default mode never reads evaluated-period results; aggregate mode needs explicit release.
"""
from pathlib import Path
import argparse,hashlib,itertools,math,re,csv,io,json
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1]
KEY=['branch','block','h','k']
DEFS={(558,'unbounded'):(162,'loss',(5,22,63)),(559,'unbounded'):(162,'loss',(5,22,63)),(560,'unbounded'):(162,'loss',(5,22,63)),(559,'run'):(54,'run',(22,)),(560,'extra'):(108,'extra',(22,63))}

def blocks(branch):
 return [str(q) for q in pd.period_range('2015Q1','2015Q4' if branch=='full' else '2017Q4',freq='Q')]+['2016' if branch=='full' else '2018']

def domain(ks):return set((branch,block,h,k) for branch in ('full','T2019') for block in blocks(branch) for h in (1,5,22) for k in ks)

def verify_ledger(ledger,reader):
 assert len(ledger)==648 and set(ledger.columns)=={'round',*KEY,'field','value','attempts','openings','source','sha256'}
 assert not ledger.duplicated(['round',*KEY,'field']).any()
 assert ledger.attempts.eq(1).all() and ledger.openings.eq(0).all() and np.isfinite(ledger.value).all()
 assert ledger.groupby('round').size().to_dict()=={558:162,559:216,560:270}
 assert set(ledger.source)=={f'early_{n}/{name}.csv' for n,name in DEFS}
 for (n,name),(count,field,ks) in DEFS.items():
  source=f'early_{n}/{name}.csv';q=ledger.loc[ledger.source.eq(source)]
  assert len(q)==count and q['round'].eq(n).all() and q.field.eq(field).all()
  assert q.sha256.nunique()==1 and re.fullmatch('[a-f0-9]{64}',q.sha256.iloc[0])
  raw,content=reader(source);assert hashlib.sha256(content).hexdigest()==q.sha256.iloc[0]
  assert len(raw)==count and not raw.duplicated(KEY).any() and set(map(tuple,raw[KEY].to_numpy()))==domain(ks)
  a=q.set_index(KEY).sort_index();b=raw.set_index(KEY).sort_index();pd.testing.assert_index_equal(a.index,b.index)
  np.testing.assert_array_equal(a.value,b.loss)
 return dict(attempts=int(ledger.attempts.sum()),openings=int(ledger.openings.sum()),by_round=ledger.groupby('round').size().to_dict())

def reader(path):
 p=R/path
 return pd.read_csv(p,dtype={'block':str},float_precision='round_trip'),p.read_bytes()

def early():
 ledger=pd.read_csv(R/'g006/knowledge/EARLY_558_560.csv',dtype={'block':str},float_precision='round_trip')
 result=verify_ledger(ledger,reader);print('PASS648 exact early values/keys/SHA;486 V+54run+108extra;648attempts,0evaluation openings',flush=True)
 rows=[]
 for n in (558,559,560):
  validation,_=reader(f'early_{n}/validation.csv');unbounded,_=reader(f'early_{n}/unbounded.csv')
  assert len(validation)==162 and set(map(tuple,validation[KEY].to_numpy()))==domain((5,22,63))
  v=validation.set_index(KEY).sort_index();u=unbounded.set_index(KEY).reindex(v.index)
  for branch,year in [('full','2016'),('T2019','2018')]:
   q=v.loc[branch].copy();win=(q.model<q.control)&(q.model<q.v0)&(q.model<q.diagonal)&(q.model<u.loc[branch].loss)
   for h,k in itertools.product((1,5,22),(5,22,63)):
    mask=(q.index.get_level_values('h')==h)&(q.index.get_level_values('k')==k);ext=q.index.get_level_values('block')==year
    outer=q.loc[mask&ext].iloc[0];quarters=int(win[mask&~ext].sum())
    rows.append(dict(round=n,branch=branch,h=h,k=k,outer_win=bool(win[mask&ext].item()),quarter_wins=quarters,quarters=4 if branch=='full' else 12,model=outer.model,control=outer.control,level=outer.v0,diagonal=outer.diagonal))
  decision=(R/f'early_{n}/DECISION.md').read_text();assert 'Ни' in decision and ('допущена' in decision or 'не проходит' in decision or 'нет допуска' in decision)
 a=pd.DataFrame(rows);a.to_csv(R/'proverka/EARLY_SUMMARY_558_560.csv',index=False)
 # K561 published early claims.
 v,_=reader('early_558/validation.csv');u,_=reader('early_558/unbounded.csv');q=a[a['round'].eq(558)]
 assert q.quarter_wins.eq(0).all() and q.loc[q.branch.eq('full'),'model'].gt(q.loc[q.branch.eq('full'),'control']).all()
 for branch,year in [('full','2016'),('T2019','2018')]:
  z=v[v.branch.eq(branch)&v.block.eq(year)&v.h.eq(22)];assert (z.v0-z.model).abs().max()<5e-9
 d,_=reader('early_558/diagnostics.csv');c,_=reader('early_558/calibration.csv')
 for branch,target in [('full','0.00000671'),('T2019','0.00000806')]:assert format(d[d.branch.eq(branch)&d.h.eq(22)&d.k.eq(22)].sd_x.mean(),'.8f')==target
 assert c.days1.tolist()==[79,72,72] and not c.weak.any() and not c.limited_r1.any() and not c.limited_ratio.any() and c.lam.lt(1).all()
 # K562 probability claims use18 means across17, not independent trials.
 p,_=reader('early_559/probability.csv');v,_=reader('early_559/validation.csv');u,_=reader('early_559/unbounded.csv')
 g=p.groupby(['branch','h','k'])[['brier_p','brier_q','brier_v']].mean();assert len(g)==18 and g.brier_p.gt(g.brier_q).all();assert g.brier_p.lt(g.brier_v).sum()==5
 ext=v[v.block.isin(['2016','2018'])].set_index(KEY);uu=u.set_index(KEY).loc[ext.index];assert ext.model.lt(uu.loss).sum()==7
 for branch,n,hits,delta in [('full',3910,3325,-.000149),('T2019',3944,3243,.000201)]:
  z=p[p.branch.eq(branch)&p.h.eq(22)&p.k.eq(63)];assert z.n.sum()==n and z.hits.sum()==hits
  q=ext.loc[(branch,'2016' if branch=='full' else '2018',22,63)];assert format(q.model-q.v0,'.6f')==format(delta,'.6f')
  sums=p[p.branch.eq(branch)&p.h.eq(22)].groupby('k').false_loss.sum();assert sums.gt(0).all() if branch=='full' else sums.lt(0).all()
 # K563 conditional size/tail claims.
 s,_=reader('early_560/severity.csv');v,_=reader('early_560/validation.csv')
 assert v[v.block.eq('2016')].model.gt(v[v.block.eq('2016')].control).all() and v[v.block.eq('2018')].model.lt(v[v.block.eq('2018')].v0).all()
 for branch,n,tail,sz,zero in [('full',3325,117,.87196,.85713),('T2019',3243,134,.97776,1.02131)]:
  q=s[s.branch.eq(branch)&s.h.eq(22)&s.k.eq(63)];assert q.hits.sum()==n and q['tail'].sum()==tail
  assert format(q.size_p.mean(),'.5f')==format(sz,'.5f') and format(q.size0.mean(),'.5f')==format(zero,'.5f')
  assert q.brier.mean()>q.brier0.mean()
 print('PASS published DECISION558/559/560 values,quarter failures,probability/conditional size/tail claims; early-only',flush=True)
 return result

G={'full':{1:.292,5:.469,22:.678},'T2019':{1:.207,5:.293,22:.310}}
G['extended']=G['full']
BEST={'full':{1:.3598,5:.6255,22:.8010},'T2019':{1:.2676,5:.3711,22:.3969}}
def read(path):
    with path.open() as f:
        header=next(f);lines=[]
        for line in f:
            if int(line.split(',',2)[1])<=560:lines.append(line)
    return list(csv.DictReader(io.StringIO(header+''.join(lines))))

def aggregates():
    t = (R/'SVODKA_558_560.md').read_text()
    f = (R/'OTCHET_krugi_558_560.md').read_text()
    assert t.strip() in f
    score = {n: pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period', 'h', 'pravilo']).m17
             for n in (152, 558, 559, 560)}
    ru = lambda v, d=6: f'{v:.{d}f}'.replace('.', ',').replace('-', '−')
    for per, h, goal, val, diff, status in re.findall(r'^(full|2019)\s+(1|5|22)\s+([0-9,]+)\s+([0-9,]+)\s+([+−][0-9,]+)\s+(да|выше)\s*$', t, re.M):
        per, h = ('T2019' if per == '2019' else per), int(h)
        v, g = score[152].loc[(per, h, 'H152_P22')], G[per][h]
        assert goal == ru(g, 3) and val == ru(v) and diff.replace('−', '-') == f'{v-g:+.6f}'.replace('.', ',')
        assert status == ('да' if v <= g else 'выше')
    for label, per in [('По 03.02.2026', 'extended'), ('Без 2022', 'full_bez2022')]:
        row = re.search(r'^'+re.escape(label)+r'\s+([0-9,]+)\s+([0-9,]+)\s+([0-9,]+)', t, re.M)
        assert row and list(row.groups()) == [ru(score[152].loc[(per, h, 'H152_P22')]) for h in (1, 5, 22)]
    b0 = pd.read_csv(R/'krug_152/DM_BENCHMARKS.csv')
    b0 = b0[b0.pravilo.eq('H152_P22') & b0.benchmark.eq('harj')].set_index(['period', 'h'])
    rows = re.findall(r'^\s*(1|5|22)\s+([0-9,eE−+]+)\s+([0-9,eE−+]+)\s+([0-9,eE−+]+)\s+([0-9,eE−+]+)\s*$', t, re.M)
    assert len(rows) == 3
    for h, p, h3, h9, without in rows:
        h = int(h)
        q = b0.loc[('full', h)]
        assert [p, h3, h9] == [ru(v, 5) for v in (q.p2, q.p2_holm3_harj, q.p2_holm9)]
        v = b0.loc[('full_bez2022', h), 'p2']
        assert without == (f'{v:.2e}'.replace('.', ',').replace('-', '−') if v < 1e-4 else ru(v, 5))
    print('PASS baseline12M17/6goals/deltas/statuses/15p-Holm')
    candidates = []
    sections = re.findall(r'^### (H(558|559|560)_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)', f, re.M | re.S)
    assert len(sections) == 9
    for name, ns, sec in sections:
        n = int(ns)
        candidates.append((n, name))
        s = score[n]
        b = pd.read_csv(R/f'krug_{n}/DM_BENCHMARKS.csv')
        family = b[b.pravilo.eq(name) & b.period.eq('full')].sort_values('p2')
        assert len(family) == 9 and family.benchmark.nunique() == 3
        running = 0.
        for j, row in enumerate(family.itertuples()):
            running = max(running, min(1., (9-j)*row.p2))
            assert math.isclose(running, row.p2_holm9, abs_tol=1e-14, rel_tol=1e-12)
        b = b[b.pravilo.eq(name) & b.benchmark.eq('harj')].set_index(['period', 'h'])
        z = pd.read_csv(R/f'krug_{n}/ZNACH.csv').set_index(['period', 'h', 'pravilo'])
        facts = re.findall(r'^(2017–25|2019|03\.02)\s+(1|5|22)\s+([0-9.]+)\s+([0-9.]+)\s+([+−-][0-9.]+)\s+(да|нет)\s*$', sec, re.M)
        assert len(facts) == 9
        for per, h, goal, val, diff, status in facts:
            per = {'2017–25': 'full', '2019': 'T2019', '03.02': 'extended'}[per]
            h = int(h)
            v, g = s.loc[(per, h, name)], G[per][h]
            assert float(goal) == g and val == f'{v:.6f}'
            assert diff.replace('−', '-') == f'{v-g:+.6f}'
            assert status == ('да' if v <= g else 'нет')
        ps = re.findall(r'^\s*(1|5|22)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s*$', sec, re.M)
        assert len(ps) == 3
        for h, *tokens in ps:
            h = int(h)
            q = b.loc[('full', h)]
            expected = [q.p2, q.p2_holm3_harj, q.p2_holm9, b.loc[('full_bez2022', h), 'p2'], z.loc[('extended', h, name), 'p2']]
            assert tokens == [f'{v:.4g}' for v in expected]
        six = [(p, h) for p in ('full', 'T2019') for h in (1, 5, 22)]
        beats = sum(s.loc[(p, h, name)] < BEST[p][h] for p, h in six)
        hits = sum(s.loc[(p, h, name)] <= G[p][h] for p, h in six)
        levels = [beats == 6, all(s.loc[('full', h, name)] <= v for h, v in ((1, .3), (5, .6), (22, .7))),
                  all(b.loc[('full', h), 'p2'] < .01 for h in (1, 5, 22)), hits == 6]
        assert beats == 5 and hits == 2
        line = re.escape(name)+r'\s+5/6\s+2/6\s+'+r'\s+'.join(r'\+' if v else '−' for v in levels)
        assert re.search(line, f)
    for label, per in [('full', 'full'), ('2019', 'T2019')]:
        q = re.search(r'^'+label+r'\s+([0-9,]+)\s+([0-9,]+)\s+([0-9,]+)\s*\n\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)\s+(H[0-9]+_P[0-9]+)', t, re.M)
        assert q
        win = [min(candidates, key=lambda x: score[x[0]].loc[(per, h, x[1])]) for h in (1, 5, 22)]
        assert list(q.groups()) == [f'{score[n].loc[(per,h,name)]:.6f}'.replace('.', ',') for h, (n, name) in zip((1, 5, 22), win)]+[name for n, name in win]
    print('PASS 81 goal/fact/delta/status rows,135 p/Holm cells,9 stage rows,6 minima')

    # Already published narrative and cumulative counters, no new scores.
    for k in (5,22,63):
        assert score[559].loc[('T2019',22,f'H559_P{k}')]>score[558].loc[('T2019',22,'H558_P22')]
        assert score[560].loc[('T2019',22,f'H560_P{k}')]<score[559].loc[('T2019',22,'H559_P22')]
    for h in (1,5,22):
        for k in (5,22,63):assert score[559].loc[('T2019',h,f'H559_P{k}')]>score[558].loc[('T2019',h,'H558_P22')]
    delta=score[560].loc[('T2019',22,'H560_P22')]-score[559].loc[('T2019',22,'H559_P22')]
    assert format(delta,'.6f')=='-0.002887'
    q=pd.read_csv(R/'deep_560/DELTA_GROUPS.csv',dtype={'key':str},float_precision='round_trip')
    z=q[q.rule.eq('H560_P22')&q.h.eq(22)&q.period.eq('T2019')&q.axis.eq('month')].set_index('key');assert format(z.loc['2019-12','dq'],'.6f')=='-0.002033'
    assert format(score[560].loc[('T2019',22,'H560_P22')]-score[152].loc[('T2019',22,'H152_P22')],'.5f')=='0.01135'
    for per,target in [('full',.002052),('full_bez2022',-.000033)]:assert format(score[560].loc[(per,22,'H560_P22')]-score[559].loc[(per,22,'H559_P22')],'.6f')==format(target,'.6f')
    base=score[152].loc[('T2019',22,'H152_P22')];joint=pd.read_csv(R/'deep_560/JOINT.csv',float_precision='round_trip');matched=joint[joint.period.eq('T2019')&joint.h.eq(22)].set_index('k')
    ideals=[base-matched.loc[k,'oracle'] for k in (5,22,63)];assert [format(v,'.6f') for v in ideals]==['0.368783','0.369114','0.369752']
    cors=matched[['c12','c13','c23']].to_numpy();assert cors.min()>=.952 and cors.max()<=1. and '0,952' in t and '1,000' in t
    print('PASS published tail/month contrasts,all9test losses,JOINT ideals/correlations',flush=True)
    inv=pd.read_csv(R/'g006/sources/S13_inventory.csv').set_index('slot',verify_integrity=True);ind=[json.loads(line) for line in (R/'g006/sources/S13_independent.jsonl').read_text().splitlines() if line.strip()]
    assert len(inv)==24 and inv.sha.notna().sum()==16 and len(ind)==2
    for row in ind:assert row['sha']==inv.loc[row['slot'],'sha'] and row['admitted']==False and not row.get('publication_version_proven',False)
    print('PASS S13 published metadata24slots/16PDF hashes,2independent records,no admission; original PDF not re-read',flush=True)
    ledger=pd.read_csv(R/'g006/knowledge/EARLY_558_560.csv',dtype={'block':str},float_precision='round_trip');verify_ledger(ledger,reader)
    attempts=[x for x in read(R/'POPYTKI.csv') if int(x['krug'])<=560];opens=[x for x in read(R/'OTKRYTIYA.csv') if int(x['krug'])<=560]
    assert len(attempts)==23067 and [int(x['nomer']) for x in attempts]==list(range(1,23068))
    counts={p:(len({x['pravilo'] for x in opens if x['period']==p}),sum(x['period']==p for x in opens)) for p in ('full','T2019')}
    assert counts=={'full':(2009,6047),'T2019':(1948,5865)}
    assert 1368+648==2016 and 23067+160+3+2016==25246 and 1948+6==1954 and 5865+3+24==5892
    assert '23067' in t and '25246' in t and '2016 ранними' in t and '648 дополнительных' in t and '2009/1948' in t and '6047/5865' in t and '2009/1954' in t and '6047/5892' in t
    width=max(len(line) for block in re.findall(r'```\n(.*?)```',f,re.S) for line in block.splitlines());assert width<=60
    print('PASS cumulative23067/25246attempts,2009/1948→2009/1954pairs,6047/5865→6047/5892numbers;648early0openings;width',width,flush=True)
    for n in (558,559,560):print('Numerical verdict',n,(R/f'proverka/VERDIKT_{n}.md').exists(),'; aggregate checks do not replace reconstruction')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--aggregate-ready',action='store_true');args=parser.parse_args()
    early()
    if args.aggregate_ready:aggregates()
if __name__=='__main__':main()
