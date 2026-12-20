"""Audit previously signed exposure using only the observed date/name mask and binary signals."""
from read4 import load,table,a,HERE,np,json
from audit4 import matrix
import sys


def rebuild(signal,valid):
    assert signal.shape==valid.shape and len(signal)%9==0
    used = np.zeros_like(signal)
    carried = np.zeros_like(signal)
    times = np.arange(len(valid))
    for j in range(signal.shape[1]):
        t = times[valid[:,j]]
        used[t[1:],j] = signal[t[:-1],j]
        where = np.searchsorted(t,times,side='right')-1
        carried[where>=0,j] = used[t[where[where>=0]],j]
    observed = valid.reshape(-1,9,signal.shape[1]).sum(1)
    amount = used.reshape(-1,9,signal.shape[1]).sum(1)
    return amount/np.maximum(observed,1)*a.SCALE,amount,observed,used,carried


def audit(n):
    dates = a.read_dates()
    valid = matrix.observations(dates)
    data = json.loads((HERE/f'out{n}.json').read_text())['candidates']
    fields = ['state','rights','diagnostic_close','diagnostic_next']+[
        f'{k}_{item}' for k in ('main','entry','exit','both') for item in ('held','weight','P')]
    books = load(n,fields=fields)
    rows,details = [],[]
    for k in 'ABC':
        b = books[k]
        reported = data[k]['daily_capital_peak']
        p,amount,count,used,carry = rebuild(b['state']&b['rights'],valid)
        total = p.sum(1)/17
        peak = total[-len(dates):].max()
        for case in ('close','next'):
            if n>=193:
                a.equal(p,b['diagnostic_'+case],k+case)
            a.equal(peak,reported[case],k+case+' peak')
        over = np.flatnonzero(total>1+1e-12)
        exposure,slots = [],[]
        for case in ('main','entry','exit','both'):
            h = b[case+'_held']
            y = b[case+'_P']
            w = b[case+'_weight']
            np.testing.assert_array_equal(h,w>0)
            p2 = (w*valid).reshape(-1,9,17).sum(1)*a.SCALE/np.maximum(count,1)
            a.equal(p2,y,k+case+' fractions')
            exposure.append(y[-len(dates):].sum(1).max()/17)
            slots.append(h.sum(1).max())
            a.equal(exposure[-1],reported[case],k+case+' peak')
        assert max(slots)<=3
        assert ('daily_capital' in data[k]['fail'])==(max(reported.values())>1+1e-12)
        rows.append([k,round(peak,8),len(over),*[round(v,8) for v in exposure],max(slots)])
        for i in over:
            names = []
            seq = slice(i*9,i*9+9)
            for j in np.flatnonzero(amount[i]):
                times = np.flatnonzero(used[seq,j])+10
                names.append(f'{a.TICKERS[j]} {amount[i,j]}/{count[i,j]} ('+
                             ','.join(map(str,times))+')')
            text = ' + '.join(names)
            h = i-(len(p)-len(dates))
            assert h>=0
            datestr = ', '.join(map(str,dates[max(h-1,0):h+2]))
            details.append([k,datestr,round(total[i],9),text,used[seq].sum(1).max(),
                carry[seq].sum(1).max(),b['main_held'][seq].sum(1).max()])
    print(table(['Идея','Обе диагностики','Дней выше 1','Основа','Вход','Выход','Оба','Мест'],
                rows))
    if details:
        print()
        print(table(['Идея','День и соседи','Сумма','Занято / доступно и часы МСК',
                     'Совместно на барах','С переносом','В основе'],details))


if __name__=='__main__':
    audit(int(sys.argv[1]))
