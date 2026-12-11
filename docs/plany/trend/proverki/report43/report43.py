"""One authorized saved-only report43; no gate/model/market operations."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
DOC=ROOT/'docs/plany/trend';CEL=DOC/'cel'
OUT=Path('/tmp/trend43_report_prepare')
LEDGER=Path('/tmp/trend44_run/docs/plany/trend/cel/attempts44.jsonl')
PENDING=LEDGER.parent/'reestr.csv'
AUDIT=Path('/tmp/trend43_gate_prepare/parent_result123.json')
AUDIT_SHA='c6a80214c80788718f891359754930e0bcf9ba531c75a628a686f58c926d3658'
RATE=DOC/'a_itog/stavka_dissertacii.csv'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def csv_rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def normalize(x):
    if isinstance(x,dict):return {str(k):normalize(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [normalize(v) for v in x]
    if hasattr(x,'item'):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):return None
    return x


def main():
    raw=csv_rows(CEL/'vorota.csv')
    assert len(raw)==123 and [int(r['num']) for r in raw]==list(range(1,124))
    row122=next(r for r in raw if r['num']=='122')
    saved_paths={CEL/'vorota/122'/(row122[s]+'.parquet') for s in ('s3','s4')}
    protected=set((ROOT/'scripts/trend').glob('*.py'))|set((ROOT/'tests').glob('*.py'))
    protected.update(DOC.glob('*.md'))
    protected.update(CEL.glob('*.csv'));protected.update(CEL.glob('*.json'))
    protected.update(saved_paths)
    protected.update((LEDGER,PENDING,AUDIT,RATE,Path(__file__)))
    protected.update((LEDGER.parent/'attempt44_manifests').glob('*.json'))
    before={str(p):sha(p) for p in sorted(protected)}
    assert before[str(AUDIT)]==AUDIT_SHA
    assert before[str(LEDGER)]=='efd7204a69a1a3476b2f01b4d2d30a10aca976b442f9ad7faa583a5c48ba7b7c'
    assert before[str(PENDING)]=='02051cfe16d869df72899f1eaccb4a48e02b1da6a94992131e9a9c8bf47aa2a6'
    sys.path.insert(0,str(ROOT/'scripts/trend'))
    import numpy as np
    import pandas as pd
    import cel_celi17 as ORIG
    import cel_run as R
    import cel_metr as M
    import cel_svod as SV
    import cel_itog_lib as L
    import cel_itog3_dev as DV

    def deny_root_writes(event,args):
        if event=='open':
            path,mode,flags=args
            if isinstance(path,int):return
            write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if write and OUT.resolve() not in Path(path).resolve().parents:
                raise PermissionError('Report write outside TMP: '+str(path))
        if event in ('os.mkdir','os.remove','os.rmdir','os.rename','os.symlink','os.link'):
            for path in args[:2] if event in ('os.rename','os.symlink','os.link') else args[:1]:
                if isinstance(path,(str,bytes,Path)):
                    p=Path(path).resolve()
                    if p!=OUT.resolve() and OUT.resolve() not in p.parents:
                        raise PermissionError('Mutation outside report TMP')
    sys.addaudithook(deny_root_writes)
    reg=pd.read_csv(CEL/'reestr.csv')
    assert len(reg)==2553 and reg.name.is_unique
    ledger=[json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]
    assert all(r['mode']=='razrabotka_full17_close_next' for r in ledger)
    assert all(r['status'] in ('started','completed','blocked_unit') for r in ledger)
    started={r['point_name'] for r in ledger if r['status']=='started'}
    finished={r['point_name'] for r in ledger if r['status']=='completed'}
    assert len(started)==24 and finished==started
    assert not started&set(reg.name)
    pending=csv_rows(PENDING)
    assert PENDING.read_bytes().startswith((CEL/'reestr.csv').read_bytes())
    assert len(pending)==2577 and {r['name'] for r in pending[2553:]}==started
    attempts=len(set(reg.name)|started)+SV.T003
    n_all=attempts+len(raw)+2
    assert attempts==2657 and n_all==2782
    pairs=ORIG.load_pairs();best=ORIG.best_pair(pairs)
    assert best['num']==122
    chosen={n:next(p for p in pairs if p['num']==n) for n in (122,123)}
    calendar=csv_rows(CEL/'vorota_k.csv')
    cm={int(r['num']):r for r in calendar if r['period']=='2022_2026'}
    values={}
    for n,pair in chosen.items():
        values[n]={}
        for s in ('S3','S4'):
            keys=('sharpe','ret_k','dd','wr_orig','expo','tpy_k')
            values[n][s]=dict(zip(keys,pair['metrics'][s]))
            values[n][s]['sharpe_kal']=float(cm[n][s+'_sharpe_kal'])
    audit=json.loads(AUDIT.read_text())
    assert audit['opening']==123
    for s in ('S3','S4'):
        expected=audit['strategies'][s]['aggregate_saved']
        for field,key in {'sharpe':'sharpe','ret_k':'return_calendar','dd':'drawdown_mean17',
                          'wr_orig':'win_mean17','expo':'exposure_mean17',
                          'tpy_k':'trades_calendar','sharpe_kal':'sharpe_calendar'}.items():
            assert abs(values[123][s][field]-expected[key])<1e-8, 'metadata/audit mismatch '+s+'/'+field
    assert abs(chosen[123]['lag']-audit['pair_mean17'])<1e-12
    assert chosen[123]['lag']>chosen[122]['lag']>0
    reads=[];original=pd.read_parquet
    def bounded(path,*args,**kwargs):
        assert Path(path) in saved_paths, 'unapproved parquet read'
        assert not kwargs.get('filters')
        kwargs['filters']=[('date','>=',pd.Timestamp('2022-01-03')),('date','<',pd.Timestamp('2026-02-04'))]
        q=original(path,*args,**kwargs)
        dates=pd.to_datetime(q['date'])
        assert dates.min()>=pd.Timestamp('2022-01-03') and dates.max()<pd.Timestamp('2026-02-04')
        reads.append({'path':str(path),'filters':str(kwargs['filters']),
                      'first':str(dates.min()),'last':str(dates.max()),'rows':len(q)})
        return q
    pd.read_parquet=bounded
    saved=L.load_pair(122,row122,CEL/'vorota')
    pd.read_parquet=original
    rate_rows=[]
    for r in csv_rows(RATE):
        day=pd.Timestamp(r['date'])
        if pd.Timestamp('2022-01-03')<=day<=pd.Timestamp('2026-02-03'):
            rate_rows.append((day,float(r['stavka_annual'])))
    assert rate_rows and len({d for d,_ in rate_rows})==len(rate_rows)
    assert np.isfinite([v for _,v in rate_rows]).all()
    rate=pd.Series(dict(rate_rows)).sort_index()
    assert rate.index.min()==pd.Timestamp('2022-01-03') and rate.index.max()==pd.Timestamp('2025-12-30')
    dsr=[]
    for s in ('S3','S4'):
        w=saved[s][0];ps=L.port_series(w,M.rows_of(w,*L.WIN),rate)
        assert round(L.sharpe_of(ps['ex'],ps['tot']),3)==values[122][s]['sharpe']
        for sample,trials in [('rows',[float(r[s+'_sharpe']) for r in raw]),('points',DV.distinct_trials(raw,s))]:
            for n in (len(raw),n_all):
                dsr.append({'strat':s,'sample':sample,'N':n,'available_trials':len(trials),
                            'result':L.dsr(ps,trials,n_trials=n)})
    signs,bad=SV.sign_rows(reg,raw)
    after={str(p):sha(p) for p in sorted(protected)}
    assert before==after, 'source/input/report drift; STOP'
    counts={'canonical_rows':len(reg),'historical_attempts':SV.T003,
            'pending44_distinct_started':len(started),'pending44_completed':len(finished),
            'attempts':attempts,'numbered_openings':len(raw),'historical_extra_views':2,
            'N_numbered':len(raw),'N_all_including_pending_and_extra_views':n_all}
    result={'definition':'original17/calendar; dividend after tax','best':122,'compared':chosen,
            'metrics':values,'counts':counts,'DSR_best122':dsr,'sign_coincidence':signs,
            'sign_mismatched_names':bad,'pending44_trial_names':sorted(started),
            'source_and_inputs_sha256_before':before,'source_and_inputs_sha256_after':after,
            'bounded_saved_reads':reads,'parent_oracle123_sha256':AUDIT_SHA,
            'report_RF':{'path':str(RATE),'sha256':before[str(RATE)],'first':str(rate.index.min()),
                         'last':str(rate.index.max()),'carry':'existing port_series reindex(actualdates).ffill().bfill()'},
            'limits':'No new variant, gate, market bars or simulation; DSR variance from123 available rows or distinct points, missing2 views affect Nall only. Historical breakdowns linked without recomputation.'}
    lines=['# Круг43: открытие123 хуже лучшей122, цель не достигнута','',
           'Исходная доля mean17 и календарная доходность; дивиденд после налога.',
           '123 выбран по использованному для отбора периоду, не OOS.',
           'Лучшей остаётся122; legacy121 active-only ноль не является победой.','',
           'Цели S3/S4: Ш .62/.92; доход16.4/14.8%; DD−34.9/−28%;',
           'дни51.6/52.2%. В таблице доходность/сделки — в календарный год.','',
           '```',f'{"Показатель":<16}'+''.join(f'{label:>10}' for label in ('122:S3','122:S4','123:S3','123:S4'))]
    for label,key in [('Шарп','sharpe'),('Шарп кал.','sharpe_kal'),('Дох кал,%','ret_k'),('Эксп,%','expo'),('Сделок/г','tpy_k'),('Просадка,%','dd'),('Дней+ orig17,%','wr_orig')]:
        lines.append(f'{label:<16}'+''.join(f'{values[n][s][key]:10.4f}' for n in (122,123) for s in ('S3','S4')))
    for i,label in enumerate(('Лаг Ш,%','Лаг дох,%','Лаг DD,%','Лаг дней,%')):
        lines.append(f'{label:<16}'+''.join(f'{100*chosen[n]["lags"][s][i]:10.4f}' for n in (122,123) for s in ('S3','S4')))
    lines.extend([f'Мера пары,%: 122={100*chosen[122]["lag"]:.6f}; 123={100*chosen[123]["lag"]:.6f}',
                  f'Планка: 122={chosen[122]["level"]}; 123={chosen[123]["level"]}','```','',
                  'Попыток2657 = root2553+исторические80+pending44 distinct24.',
                  'Номерных открытий123, ещё2 старых нештатных просмотра.',
                  'DSR N123 — поправка на номерные; полный N2782 включает',
                  'pending44 и2старых просмотра. Дисперсия по доступным123',
                  'trial-строкам; distinct points рядом. Missing views не выдуманы.','',
                  '```','Стр     N  variance       DSR'])
    for d in dsr:lines.append(f'{d["strat"]:3} {d["N"]:5} {d["sample"]:>8} {d["result"]["dsr"]:9.6f}')
    lines.extend(['```','','Совпадение знака dev/selection — уникальные точки и пары:','','```'])
    for key,(a,b) in signs.items():lines.append(f'{key}: {a}/{b} ({100*a/b:.2f}%)')
    lines.extend(['```','',
        'Годы/экспозиция, без2023, разработка и точный raw/zach контраст',
        'лучшей122 не менялись: [OTCHET122.md]('+str(DOC/'OTCHET122.md')+').',
        'Они здесь не пересчитывались; точный EXD122 по-прежнему отсутствует.',
        'Новые44 попытки включены только в счётчик, не в оценку их ворот.',
        'Никакой новый вариант/период/цены/heldout не открыт этим отчётом.',
        'Exact JSON и provenance: result.json; команда повторения — PLAN.md.',''])
    inside=False
    for line in lines:
        if line.startswith('```'):inside=not inside
        elif inside:assert len(line)<=60, 'report width>60'
    OUT.mkdir(exist_ok=True)
    with (OUT/'result.json').open('x') as f:json.dump(normalize(result),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    with (OUT/'REPORT.md').open('x') as f:f.write('\n'.join(lines))
    print(json.dumps({'best':122,'counts':counts,'sign':signs,'pair_measure_pct':{n:100*p['lag'] for n,p in chosen.items()},'protected':len(before)},ensure_ascii=False))


if __name__=='__main__':main()
