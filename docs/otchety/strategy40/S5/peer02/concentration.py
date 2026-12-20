"""Reconcile the requested fixed calendar decomposition of N minus REF in two signed CSVs."""
from review import blob, PIN, csv, io, json, D

FIELDS = 'gn gi b dv fee net rf xs buy'.split()


def read(key):
    assert key in ('days','ticker_year')
    end = json.loads(blob('summary01.jsonl',PIN).splitlines()[-1])
    spec = end['files'][key]
    rows = list(csv.DictReader(io.StringIO(blob('tables/'+key+'.csv',spec['sha']))))
    assert len(rows)==spec['rows']
    return [q for q in rows if q['p'] in ('N','REF')]


def analyze():
    days = {(q['p'],q['field'],q['key']):q for q in read('days')}
    def delta(f,scope):
        unit = 1 if f=='buy' else D(100)/17
        return sum((D(days['N',a,b][f])-D(days['REF',a,b][f]))*unit for a,b in scope)
    def row(scope):
        x = {f:delta(f,scope) for f in FIELDS}
        assert abs(sum(x[f] for f in FIELDS[:4])-x['fee']-x['net'])<D('1e-12')
        assert abs(x['net']-x['rf']-x['xs'])<D('1e-12')
        return x
    total = row([('all','R')])
    other = row([('year',str(y)) for y in range(2015,2022) if y!=2020])
    year = row([('year','2020')])
    month = {m:row([('period',f'2020-{m:02}')]) for m in range(1,13)}
    rest = {k:sum(item[k] for m,item in month.items() if m not in (3,4)) for k in FIELDS}
    for k in FIELDS:
        assert abs(total[k]-other[k]-year[k])<D('1e-12')
        assert abs(year[k]-sum(d[k] for d in month.values()))<D('1e-12')
    for key,vals in [('R',total),('other',other),('2020',year),('03',month[3]),('04',month[4]),('ten',rest)]:
        print(key,*(f'{k}={vals[k]:.8f}' for k in FIELDS))
    print('share',year['xs']/total['xs']*100)
    z = [q for q in read('ticker_year') if q['year']=='2020']
    tickers = {q['t'] for q in z}
    data = {(q['p'],q['t']):D(q['net']) for q in z}
    assert len(tickers)==17 and len(z)==len(data)==34
    net = {k:(data['N',k]-data['REF',k])*100/17 for k in sorted(tickers)}
    assert abs(sum(net.values())-year['net'])<D('1e-12')
    print('positive',sum(x>0 for x in net.values()),'other',{k:float(v) for k,v in net.items() if v<=0})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    analyze()
