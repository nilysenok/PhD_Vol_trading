"""Audit saved outcomes without importing signal, order, ledger or selection code."""
import matrix
import json
from pathlib import Path
import sys
import numpy as np
import audit70 as a

HERE = Path(__file__).resolve().parent
BASE = a.RUN/'S3'
HALVES = ('h1','h2')


def audit(n,attempt):
    folder = BASE/str(n)/attempt
    journal = (folder/'journal.jsonl').read_text()
    logs = [json.loads(row) for row in journal.splitlines()]
    first,last = logs[0],logs[-1]
    a.require(first['event']=='START' and last['event']=='COMPLETE','incomplete')
    a.require(first['number']==n and first['attempt']==attempt,'wrong journal')
    past = (HERE/'RESULTS.csv').read_bytes().splitlines(keepends=True)
    for name,pin in first['files'].items():
        if name=='RESULTS.csv':
            actual = a.hashlib.sha256(b''.join(past[:n-69])).hexdigest()
        else:
            actual = a.digest(HERE/name)
        a.require(actual==pin,name)
    a.require(last['result']==a.digest(folder/'result.json'),'result digest')
    data = json.loads((folder/'result.json').read_text())
    a.require(data['s4_unchanged'] and data['control_error']<=1e-12,'baseline')
    a.require(a.digest(a.RUN/'s3-70/s4.parquet')==json.loads(
        (HERE/'INPUT70.json').read_text())['local']['s4'],'S4 input')
    pins = {row['name']:row['output'] for row in logs if row['event']=='PAIR_AGREES'}
    a.require(set(pins)==set(data['ledger']) and len(pins)==logs[2]['count'],'coverage')
    dates = a.read_dates()
    book = {}
    errs = []
    valid = matrix.observations(dates)
    summary = {}
    for key,pin in pins.items():
        path = folder/(key+'.npz')
        a.require(a.digest(path)==pin,key)
        ledger = data['ledger'][key]
        book[key],err = matrix.inspect(path,key,ledger,valid)
        errs.append(err)
        with np.load(path,allow_pickle=False) as z:
            main = book[key]['main']
            a.equal(z['gross'],main['G'].mean(1),key)
            a.equal(z['fee'],main['C'].mean(1),key)
            pnl = a.net(main).mean(1)
            active = (main['P']>0).any(1)
            a.equal(z['active'],active,key)
            years = dates.astype('datetime64[Y]').astype(str)
            totals = {year:float(pnl[years==year].sum()*100) for year in sorted(set(years))}
            by_stock = dict(zip(a.TICKERS,a.PP*a.net(main).sum(0)))
            summary[key] = dict(years=totals,stocks=by_stock,gross=100*z['gross'].sum(),
                fees=100*z['fee'].sum(),payouts=100*z['payout'].sum(),interest=100*z['interest'].sum(),
                idle=int((~active).sum()),loss=int((pnl<0).sum()),neg_pp=100*pnl[pnl<0].sum(),
                turnover=int((z['main_fills']>0).sum()),
                peak_share=max(by_stock.values())/sum(max(0,x) for x in by_stock.values()))
            if key in ('K0','K1'):
                with np.load(a.RUN/'evidence70/02'/(key+'.npz'),allow_pickle=False) as ref:
                    for field in ref.files:
                        np.testing.assert_array_equal(z[field],ref[field])
            if key in 'ABC':
                record = data['candidates'][key]
                a.equal(100*z['interest'].sum(),record['cash_pp'],key)
                net = a.net(main).mean(1)
                cum = np.cumsum(net)
                dd = -round(float((np.maximum.accumulate(cum)-cum).max()*100),2)
                a.equal(dd,record['metrics']['main']['full']['dd_port'],key)
                a.equal(a.calendar_returns(main,np.ones(len(dates),bool),7),
                        record['metrics']['main']['full']['ret'],key)
    for key in 'ABC':
        record = data['candidates'][key]
        for ref in ('K0','K1'):
            delta,cover,months = a.verify_contrast(key+ref,dates,book[key],book[ref],record['controls'][ref])
            a.require(all(v['months']>=12 and v['stocks']>=3 for v in cover.values()),'coverage')
            if ref=='K0':
                limits = a.bootstrap(months)
                for k,v in limits.items():
                    a.equal(v,record['bootstrap'][k],key+k)
                a.require(limits['q5']<=0 and 'K0_bootstrap' in record['fail'],
                          'no independent bootstrap rejection, needs separate review')
            a.require(not record['passes_numeric'] and not record['insufficient'],'verdict')
        a.require(record['dsr']['N']==2964+3*(n-69),'DSR count')
        a.require(record['u6']['count']==157+3*(n-70),'U6 count')
    return data,summary,np.max(errs,axis=0),last['result']


def table(header,rows):
    return '\n'.join(['| '+' | '.join(str(x) for x in row)+' |'
             for row in [header,['---']*len(header),*rows]])


def fmt(x):
    return f'{x:+.2f}'.replace('.',',')


def join(values):
    return ' / '.join(map(fmt,values))


def reports(n,attempt):
    result,summary,err,pin = audit(n,attempt)
    ledger = {k:v['main'] for k,v in result['ledger'].items()}
    report = [f'# S3 · круг {n} · REJECT', f'Разработка 05.01.2015–30.12.2021, 17 бумаг, 1 765 сессий. '
        f'Все три варианта отклонены по нижней границе бутстрапа. [Карточка](CARD{n}.md), '
        f'[критика](CRIT{n}.md), [сверка](VERIFY{n}.md), [числа](out{n}.json), [журнал](log{n}.jsonl). '
        'Разности ниже даны в п. п. номинала по сумме логарифмических вкладов после комиссии. '
        'Проценты на свободные деньги учтены в Шарпе отдельно. S4 сохранена.']
    keys = ['K0','K1','A','B','C']
    report.append(table(['Книга','Закрыто','На краю','Итог','Без лучших 5%','Край','Выплаты','Расходы',
                         'Проценты','Дней без позиции','Дней потерь','Сумма потерь'],
        [[k,ledger[k]['closed'],ledger[k]['edge'],fmt(ledger[k]['total_pp']),fmt(ledger[k]['without_top_5_pp']),
          fmt(ledger[k]['edge_pp']),fmt(summary[k]['payouts']),fmt(summary[k]['fees']),fmt(summary[k]['interest']),
          summary[k]['idle'],summary[k]['loss'],fmt(summary[k]['neg_pp'])] for k in keys]))
    metrics,comparisons,proof = [],[],[]
    for k,rec in result['candidates'].items():
        m = rec['metrics']['main']['full']
        metrics.append([k,m['sharpe'],*[fmt(m[label]) for label in ('ret','dd','wr','dd_port','expo')],
                        rec['joint_loss'],round(rec['rho4'],3)])
        c0,c1 = (rec['controls'][s] for s in ('K0','K1'))
        t = c0['trading_delta_pp']
        comparisons.append([k,*[join(u[h] for h in HALVES) for u in (
            t['main'],c1['trading_delta_pp']['main'],t['entry'],t['exit'],t['both'],
            t['main_double_fee'],t['both_double_fee'])],join(c0['equal_exposure'][h]['delta_pp'] for h in HALVES)])
        boot = rec['bootstrap']
        proof.append([k,*[' и '.join(str(x['months'])+'/'+str(x['stocks']) for x in c['coverage'].values())
                      for c in (c0,c1)],boot['nonpositive'],boot['empty'],round(boot['q167'],6),round(boot['q5'],6),
                      len(rec['u6']['blocked']),round(rec['dsr']['dsr'],6),round(rec['repeated_dsr']['dsr'],6)])
    report += [table(['Идея','Шарп','Год, %','Средняя просадка, %','Прибыльные дни, %',
        'Просадка портфеля, %','Загрузка, %','Потери с S4, дней','Корреляция с S4'],metrics),
        'В парах сначала 2015–18, затем 2019–21. Сценарии цен и равная загрузка относительно К0.',
        table(['Идея','К0','К1','Позже вход','Позже выход','Позже оба','Двойные расходы',
               'Оба и расходы','Равная загрузка'],comparisons)]
    for key in ('years','stocks'):
        report.append(table(['Год' if key=='years' else 'Бумага','К0','A − К0','B − К0','C − К0'],
            [[label,fmt(x),*[fmt(summary[k][key][label]-x) for k in 'ABC']]
             for label,x in summary['K0'][key].items()]))
    contrasts = []
    for k in 'ABC':
        d = result['candidates'][k]['controls']['K1']['decomposition']['full']
        contrasts.append([k,fmt(d['added_less_removed_pp']),fmt(d['common']['delta_net_pp']),
                          fmt(d['flat']['delta_net_pp']),fmt(ledger[k]['total_pp']-ledger[k+'0']['total_pp']),
                          fmt(ledger[k]['total_pp']-ledger[k+'1']['total_pp']),
                          fmt(100*summary[k]['peak_share'])])
    report.append(table(['Идея','Добавлено минус потеряно к К1','Совпадения','Прочее',
        'X − X0','X − X1','Крупнейшая бумага среди положительных, %'],contrasts))
    rec = result['candidates']['A']
    verify = [f'# Сверка S3 · круг {n} · REJECT',
       f'Команда из S3 — `python3 -B verify.py {n} {attempt}`. SHA-256 result.json `{pin}`. '
       f'Все {len(ledger)} книг сверены по журналу. Проверены контрольные суммы файлов START, '
       'месяцы, эмитенты, исполнения, позиции, комиссии, лимит мест, суммы сделок, исключения лет и бумаг, '
       'две части разработки (2015–18 и 2019–21), разбивка по занятым дням, равная экспозиция и '
       '10 000 перевыборок. К0 и К1 совпадают с матрицами 70. '
       f'Максимальная ошибка позиции {err[0]:.3g}, комиссии {err[1]:.3g}.',
       table(['Идея','К0 месяцы/бумаги','К1 месяцы/бумаги','Неположительных','Пустых','Элемент 167',
              'Элемент 5','У6 дубли','DSR','С повтором'],proof),
       f'Проверено число сравнений У6 ({rec["u6"]["count"]}) и размер поиска DSR '
       f'({rec["dsr"]["N"]} и {rec["repeated_dsr"]["N"]} с повторами). '
       'Арифметика отказа проверена отдельным алгоритмом по сохранённым выходам. '
       'Шарпы, сами корреляции У6 и DSR этим аудитом заново не вычислены. '
       'Проверены хэш входа S4 и флаг неизменности. Две реализации сигналов и денег сопоставлены при запуске. '
       'Внешняя рецензия, доступность объёма по O и достоверность первичных цен этой проверкой не установлены.']
    return '\n\n'.join(report)+'\n','\n\n'.join(verify)+'\n'


def publish(n,attempt,write=False):
    report,proof = reports(n,attempt)
    folder = BASE/str(n)/attempt
    files = {f'REPORT{n}.md':report, f'VERIFY{n}.md':proof,
             f'log{n}.jsonl':(folder/'journal.jsonl').read_text(), f'out{n}.json':(folder/'result.json').read_text()}
    for name,content in files.items():
        p = HERE/name
        if write and not p.exists():
            p.write_text(content)
        if p.exists():
            a.require(p.read_text().startswith(content) if name.startswith('REPORT')
                      else p.read_text()==content,name)
    print(proof)


if __name__=='__main__':
    publish(int(sys.argv[1]),sys.argv[2],'--write' in sys.argv)
