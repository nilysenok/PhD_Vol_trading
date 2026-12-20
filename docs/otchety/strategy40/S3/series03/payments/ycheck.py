"""Reconcile corrected books, decisions and paired effects without regenerating signals."""
import sys
import json
from yinspect import (read_book,pair,contrast,compared,publish,archive,a,HALVES,table,join,fmt,np)
from universal3 import bootstrap,verify_contrast,rounded
from decision3 import classify
from thresholds import stamp
from yscore import size

MAP = {
    1:{k+t:'108'+k+t for k in 'ABC' for t in ('','1','2')},
    2:{k:'134'+k for k in 'ABCHGJF'},
    3:dict(A='135A',B='136C',C='147C',G='135G',J='136J',P='147P',H='147H',M='147M'),
    4:dict(A='138A',B='139A',D='138H',E='138A2',F='139H',G='139F',J='139A2')}
REFS = {1:{k:[k+'1',k+'2'] for k in 'ABC'},2:dict(A='HG',B='HJ',C='HF'),
        3:dict(A='G',B='J',C='PHM'),4:dict(A='DE',B='FGJ')}


def quantity(rec,c,b,permitted):
    identical = np.array_equal(c['P']>0,b['P']>0)
    assert ('quantity_delta' in rec)==(permitted and identical)
    if 'quantity_delta' not in rec:
        return rec
    issues = rec['fail'].copy()
    for h in HALVES:
        effect = rec['controls']['K1']['trading_delta_pp']['main'][h]
        a.equal(rec['quantity_delta'][h],effect,'weight effect')
        if effect<=0:
            issues.remove('K1_size_'+h)
        assert 'K1_added_less_removed_'+h not in issues
        issues.append('K1_added_less_removed_'+h)
    return dict(rec,fail=issues,passes_numeric=False)


def assess(n,attempt):
    data,w,parts,dates,folder,head,pin,files = read_book(n,attempt)
    assert set(w)==set(MAP[n])|{'K0','K1'}
    records = data['candidates']
    money,checks,risks,extras,source = [],[],[],[],[]
    for k,r in records.items():
        name = MAP[n][k]
        info = quantity(r,w[k]['main'],w['K1']['main'],n in (2,3))
        supports = []
        for ref in ('K0','K1'):
            controls = r['controls'][ref]
            _,cover,calendar = verify_contrast(k+ref,dates,w[k],w[ref],controls)
            supports.append(' и '.join(f"{v['months']}/{v['stocks']}" for v in cover.values()))
            if ref=='K0':
                limits = bootstrap(calendar)
                for key,value in limits.items():
                    if value==-np.inf:
                        assert r['bootstrap'][key] is None
                    else:
                        a.equal(value,r['bootstrap'][key],key)
        classify(info,limits)
        assert r['passes_numeric'] is (not r['fail'] and not r['insufficient'])
        assert r['n_sharpes']==1218+size(n) and r['dsr']['N']==3282+size(n)
        assert r['u6']['count']==472+size(n)
        status = 'INSUFFICIENT' if r['insufficient'] else ('REJECT' if r['fail'] else 'NUMERIC_PASS')
        checks.append([k,name,status,*supports,limits['nonpositive'],limits['empty'],
                       *[rounded(limits[tag],6) for tag in ('q167','q5','q3','q2')],
                       len(r['u6']['blocked']),rounded(r['dsr']['dsr'],6),rounded(r['repeated_dsr']['dsr'],6)])
        c,t = r['controls']['K0'],r['controls']['K1']
        series = c['trading_delta_pp']
        money.append([k,*[join(u[h] for h in HALVES) for u in (
            series['main'],t['trading_delta_pp']['main'],series['entry'],series['exit'],series['both'],
            series['main_double_fee'],series['both_double_fee'])],join(c['equal_exposure'][h]['delta_pp'] for h in HALVES)])
        metrics = r['metrics']['main']['full']
        risks.append([k,metrics['sharpe'],*[fmt(metrics[x]) for x in ('ret','dd','wr','dd_port','expo')],
                      int(stamp(r)),r['joint_loss'],rounded(r['rho4'],3)])
        for ref in REFS[n][k]:
            extras.extend(pair(w,dates,k,ref))
        net = a.PP*(a.net(w[k]['main'])-a.net(w['K0']['main']))
        years = dates.astype('datetime64[Y]').astype(str)
        by_year = {y:net[years==y].sum() for y in sorted(set(years))}
        for kind,values in [('Годы',by_year),('Бумаги',dict(zip(a.TICKERS,net.sum(0))))]:
            lo,hi = sorted(values,key=values.get)[::len(values)-1]
            source.append([k,kind,lo,fmt(values[lo]),hi,fmt(values[hi]),fmt(net.sum()-values[hi])])
    first = records['A']
    assert all(r['repeated_dsr']['N']==first['repeated_dsr']['N'] for r in records.values())
    proof = [f'# Сверка Y{n}',f'Команда `python3 -B ycheck.py {n} {attempt}`. SHA-256 результата `{pin}`. '
        f'У6 по {first["u6"]["count"]} сопоставлениям, дисперсия по {first["n_sharpes"]} Шарпам, '
        f'N={first["dsr"]["N"]} и {first["repeated_dsr"]["N"]} с повторами.',
        table(['Y','Было','Исход','К0 мес./имён','К1 мес./имён','Неположительных','Пустых','167',
               '5','3','2','У6','DSR','С повтором'],checks),
        'Сверены привязки, К0 и К1 с 70, S4, веса, расходы и разложение, '
        'разности и исключения, обе части, стрессы, 10 000 перевыборок и флаги решения. '
        'Счётчики проверены. Отдельная арифметика Шарпов, У6 и DSR у ведущего.']
    report = [f'# S3 · поправка Y{n}',f'[Карточка](CARD{n}.md) · [критика](CRIT{n}.md) · '
        f'[сверка](VERIFY{n}.md) · [результат](out{n}.json) · [журнал](log{n}.jsonl). '
        'Пары чисел в порядке 2015–18 и 2019–21. Суммы в п. п. номинала после платы. '
        'Изменения по H1 и модуль по дням и бумагам относительно исходных книг.',
        head,table(['Y','Шарп','Год','Просадка','Приб. дни','Просадка портфеля','Загрузка',
                    'Четыре порога','Потери с S4','Корреляция'],risks),
        table(['Y','К0','К1','Вход','Выход','Оба','Плата ×2','Оба ×2','Равная загрузка'],money),
        table(['Y','К К0','Худший','Вклад','Лучший','Вклад','Без лучшего'],source),compared(extras),
        contrast(folder,dates,MAP[n])]
    publish(n,files,report,proof)


if __name__=='__main__':
    assess(int(sys.argv[1]),sys.argv[2])
