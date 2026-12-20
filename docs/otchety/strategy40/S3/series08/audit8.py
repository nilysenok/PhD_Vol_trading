"""Verify saved triads independent of their sign or numerical eligibility."""
import csv
import json
import sys
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0,str(PARENT))
sys.path.insert(0,str(PARENT/'series03'))
from verify import a,matrix,BASE,HALVES,table
from contrast3 import verify_contrast
from thresholds import stamp
from review8 import verify as review_external
from decision3 import classify,decide,outcome


def fmt(x):
    return 'н/д' if x is None else f'{x:+.2f}'.replace('.',',')


def join(values):
    return ' / '.join(map(fmt,values))


def rounded(x,places):
    return 'н/д' if x is None else round(x,places)
from audit70 import require


def diagnostics(w,dates):
    result = []
    for ref in ('K1','H'):
        if ref not in w:
            continue
        for key in 'ABC':
            gross,normalized,added = [],[],[]
            for half in HALVES:
                ix = a.rubrics(dates)[half]
                net,expo = [],[]
                for name in (key,ref):
                    b = w[name]['main']
                    net.append(a.PP*a.net(b)[ix].sum())
                    expo.append(b['P'][ix].sum()/17)
                gross.append(net[0]-net[1])
                normalized.append(None if min(expo)==0 else min(expo)*(net[0]/expo[0]-net[1]/expo[1]))
                added.append(expo[0]-expo[1])
            result.append([key,ref,join(gross),join(normalized),join(added)])
    return table(['Идея','Контроль','Чистая разность','Равная загрузка','Разница дней полного капитала'],result)



def bootstrap(monthly):
    rng = np.random.Generator(np.random.PCG64(131))
    output = []
    for amount, active in monthly:
        size = len(amount)
        require(size in (48, 36), "calendar months for bootstrap")
        starts = rng.integers(0, size, size=(10000, size // 3))
        samples = ((starts[:, :, None] + np.arange(3)) % size).reshape(10000, size)
        numerator = np.where(active[samples], amount[samples], 0).sum(axis=1)
        denominator = active[samples].sum(axis=1)
        mean = np.full(10000, -np.inf)
        np.divide(numerator, denominator, where=denominator > 0, out=mean)
        output.append(mean)
    ordered = np.sort(np.minimum(*output))
    return {
        "q1":float(ordered[0]), "q2":float(ordered[1]), "q3":float(ordered[2]), "q167": float(ordered[166]), "q5": float(ordered[4]),
        "empty": int(np.count_nonzero(np.isneginf(ordered))),
        "nonpositive": int(np.count_nonzero(ordered <= 0)),
    }


def assess(n,attempt):
    a.require(350<=n<=389,'eighth plan')
    folder = BASE/str(n)/attempt
    journal = (folder/'journal.jsonl').read_text()
    logs = list(map(json.loads,journal.splitlines()))
    first,last = logs[0],logs[-1]
    result = (folder/'result.json').read_text()
    data = json.loads(result)
    a.require(first['event']=='START' and last['event']=='COMPLETE','incomplete')
    a.require(first['number']==n and first['attempt']==attempt,'identifier')
    a.require(a.digest(folder/'result.json')==last['result'],'result')
    for name,pin in first['files'].items():
        p = HERE/name
        if name=='RESULTS.csv':
            actual = a.hashlib.sha256(b''.join(p.read_bytes().splitlines(keepends=True)[:n-349])).hexdigest()
        else:
            actual = a.digest(p)
        a.require(actual==pin,name)
    a.require(data['s4_unchanged'] and data['control_error']<=1e-12,'baseline')
    a.require(a.digest(a.RUN/'s3-70/s4.parquet')==json.loads(
        (PARENT/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    pins = {row['name']:row['output'] for row in logs if row['event']=='PAIR_AGREES'}
    a.require(set(pins)==set(data['ledger']) and len(pins)==logs[2]['count'],'books')
    dates = a.read_dates()
    valid = matrix.observations(dates)
    w,stats,checks = {},[],[]
    for k,pin in pins.items():
        path = folder/(k+'.npz')
        a.require(a.digest(path)==pin,k)
        w[k],err = matrix.inspect(path,k,data['ledger'][k],valid)
        with np.load(path) as z:
            if k in ('K0','K1'):
                with np.load(a.RUN/'evidence70/02'/(k+'.npz')) as ref:
                    for name in ref.files:
                        np.testing.assert_array_equal(z[name],ref[name])
            for label in data['ledger'][k]:
                if label+'_rights' in z:
                    a.require(not ((z[label+'_fills']>0)&~z[label+'_rights']).any(),k+' buy')
            a.equal(z['gross'],z['night']+z['intra']+z['payout'],k+' split')
            a.equal(z['gross']-z['fee'],a.net(w[k]['main']).mean(1),k+' daily')
            if k in ('K0','K1','A','B','C','H','Cash'):
                ledger = data['ledger'][k]['main']
                s = z['gross']-z['fee']
                stats.append([k,ledger['closed'],ledger['edge'],fmt(ledger['total_pp']),
                    fmt(ledger['without_top_5_pp']),fmt(ledger['edge_pp']),int((~z['active']).sum()),
                    int((s<0).sum()),fmt(100*s[s<0].sum()),fmt(100*z['fee'].sum()),
                    fmt(100*z['payout'].sum()),fmt(100*z['interest'].sum())])
    checks,metrics,execution,attribution = [],[],[],[]
    states = {}
    for key,record in data['candidates'].items():
        coverage = []
        for ref in ('K0','K1'):
            c = record['controls'][ref]
            delta,cover,months = verify_contrast(key+ref,dates,w[key],w[ref],c)
            coverage.append(' и '.join(str(v['months'])+'/'+str(v['stocks']) for v in cover.values()))
            if ref=='K0':
                limits = bootstrap(months)
                for k,v in limits.items():
                    if v==-np.inf:
                        a.require(record['bootstrap'][k] is None,'empty bootstrap')
                    else:
                        a.equal(v,record['bootstrap'][k],key+k)
        states[key] = classify(record,limits)
        for scenario,b in w[key].items():
            a.equal(b['P'].sum(axis=1).max()/17,record['daily_capital_peak'][scenario],key+scenario)
        a.require(record['n_sharpes']==1760+3*(n-349),'Sharpe sample')
        a.require(record['dsr']['N']==3824+3*(n-349) and record['u6']['count']==1017+3*(n-350),'search')
        checks.append([key,states[key],*coverage,limits['nonpositive'],
            limits['empty'],rounded(limits['q167'],6),rounded(limits['q5'],6),rounded(limits['q3'],6),rounded(limits['q2'],6),rounded(limits['q1'],6),len(record['u6']['blocked']),
            rounded(record['dsr']['dsr'],6),rounded(record['repeated_dsr']['dsr'],6)])
        m = record['metrics']['main']['full']
        metrics.append([key,m['sharpe'],*[fmt(m[label]) for label in ('ret','dd','wr','dd_port','expo')],
                        record['joint_loss'],rounded(record['rho4'],3)])
        c0,c1 = (record['controls'][s] for s in ('K0','K1'))
        t = c0['trading_delta_pp']
        execution.append([key,*[join(u[h] for h in HALVES) for u in (
            t['main'],c1['trading_delta_pp']['main'],t['entry'],t['exit'],t['both'],
            t['main_double_fee'],t['both_double_fee'])],join(c0['equal_exposure'][h]['delta_pp'] for h in HALVES)])
        d = c1['decomposition']
        attribution.append([key,join(d[h]['added_less_removed_pp'] for h in HALVES),
            join(d[h]['common']['delta_net_pp'] for h in HALVES),
            join(d[h]['flat']['delta_net_pp'] for h in HALVES),
            join(c1['trading_delta_pp']['main_double_fee'][h] for h in HALVES)])
    verdict = outcome(states)
    tool = 'audit8'
    tail = ('Сверены все численные причины и отметка допуска. NUMERIC_PASS требует '
            'разбора дополнительных условий карточки. Итоговое решение по таким вариантам '
            'записывается в разборе до регистрации. ' if n>=350 else
            'При смешанном составе итоговый отказ отражает достаточные для отказа опыты. ')
    rec = data['candidates']['A']
    proof = [f'# Сверка {n} · {verdict}',
        f'Команда `python3 -B {tool}.py {n} {attempt}`. SHA-256 результата `{last["result"]}`. '
        f'У6 по {rec["u6"]["count"]} сопоставлениям. Дисперсия по {rec["n_sharpes"]} Шарпам, '
        f'N={rec["dsr"]["N"]} и {rec["repeated_dsr"]["N"]} с повторами.',
        table(['Идея','Исход','К0 месяцы/бумаги','К1 месяцы/бумаги','Неположительных','Пустых','Элемент 167',
              'Элемент 5','Элемент 3','Элемент 2','Элемент 1','У6 дубли','DSR','С повтором'],checks),
        'Сверены хэши START и книг, идентичность К0 и К1 с 70, вход S4 и флаг неизменности. '
        'По выходам проверены позиции, комиссии, лимит мест, суммы сделок, разбивка валового вклада, '
        'обе части и оба контроля, сдвиги, исключения, равная загрузка и 10 000 перевыборок. '
        'Недостаточность зафиксирована по фактическим месяцам и бумагам каждой части. '
        + tail + 'Вариант с нехваткой наблюдений не считается опровергнутым. Шарпы, У6 и DSR отдельно не пересчитаны.']
    report = [f'# S3 · круг {n} · {verdict}',
        f'Разработка 05.01.2015–30.12.2021, [карточка](CARD{n}.md), [критика](CRIT{n}.md), '
        f'[сверка](VERIFY{n}.md), [числа](out{n}.json), [журнал](log{n}.jsonl). '
        'Деньги в п. п. номинала, пары за 2015–18 и 2019–21. Сценарии цен к К0.',
        table(['Книга','Закрыто','На краю','Итог','Без 5%','Край','Простой','Дни потерь',
               'Потери','Комиссии','Выплаты','Проценты'],stats),
        table(['Идея','Шарп','Год, %','Средняя просадка, %','Прибыльные дни, %',
               'Просадка портфеля, %','Загрузка, %','Потери с S4, дней','Корреляция с S4'],metrics),
        table(['Идея','К0','К1','Позже вход','Позже выход','Позже оба','Двойные расходы',
               'Оба и расходы','Равная загрузка'],execution),
        table(['Идея','Добавлено минус исключено к К1','Совпадения','Прочее','Двойные расходы к К1'],attribution)]
    report.append(diagnostics(w,dates))
    years = dates.astype('datetime64[Y]').astype(str)
    mask = np.ones_like(years,bool)
    for label,keys in [('Год',sorted(set(years))),('Бумага',a.TICKERS)]:
        rows = []
        for j,k in enumerate(keys):
            vals = [a.PP*a.net(w[name]['main'])[years==k if label=='Год' else mask,
                      slice(None) if label=='Год' else j].sum() for name in ('K0','A','B','C')]
            rows.append([k,fmt(vals[0]),*[fmt(x-vals[0]) for x in vals[1:]]])
        report.append(table([label,'К0','A − К0','B − К0','C − К0'],rows))
    report.append(review_external(first,data,folder,table))
    return states,{f'REPORT{n}.md':'\n\n'.join(report)+'\n',f'VERIFY{n}.md':'\n\n'.join(proof)+'\n',
                    f'out{n}.json':result,f'log{n}.jsonl':journal}


def main(n,attempt):
    states,files = assess(n,attempt)
    for name,content in files.items():
        path = HERE/name
        if '--write' in sys.argv and not path.exists():
            a.require(n>=350,'immutable archive')
            with path.open('x') as out:
                out.write(content)
        a.require(path.read_text().startswith(content) if name.startswith('REPORT')
                  else path.read_text()==content,name)
    print(files[f'VERIFY{n}.md'])
    if '--register' in sys.argv:
        a.require(n>=350,'immutable archive')
        records = json.loads(files[f'out{n}.json'])['candidates']
        levels = {k:stamp(records[k]) for k in states if states[k]=='NUMERIC_PASS'}
        verdict = decide(states,(HERE/f'REPORT{n}.md').read_text(),levels)
        rows = HERE/'RESULTS.csv'
        a.require(len(list(csv.DictReader(rows.open())))==n-350,'order')
        row = [n-349,a.digest(HERE/'PLAN.csv'),verdict]
        for kind in ('REPORT','VERIFY'):
            out = HERE/f'{kind}{n}.md'
            if kind=='REPORT':
                a.require('## Разбор тройки' in out.read_text(),'review')
            row.extend([out.name,a.digest(out)])
        with rows.open('a') as f:
            csv.writer(f,lineterminator='\n').writerow(row)


if __name__=='__main__':
    main(int(sys.argv[1]),sys.argv[2])
