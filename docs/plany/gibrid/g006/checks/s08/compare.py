"""Audit structured metadata only. Primary code is not a dependency."""
from collections import Counter,defaultdict
from followup import *
import datetime as dt

def index(rows):
    x={d['slot']:d for d in rows}
    assert len(x)==len(rows)
    return x


def compare_docs(own,ev,prefix):
    primary=index(load(FOLDER/(prefix+'documents.csv')))
    windows=index(load(FOLDER/(prefix+'windows.csv')))
    assert list(primary)==list(windows)==list(own)
    external=index(load(FOLDER/(prefix+'requests.csv')))
    ownlog=load(HERE/(prefix+'http.csv'))
    rows=[]
    for key,x in own.items():
        d=primary[key]
        y=windows[key]
        logs=[r for r in ownlog if r['slot']==key]
        assert logs[-1]['status']==external[key]['http']=='200'
        assert (len(logs)==1 or len(logs)==2 and logs[0]['status']=='network')
        assert d['source']==BASE+x['name']==external[key]['url']==logs[-1]['url']
        assert d['sha256']==x['sha'] and d['size']==x['size']
        result=dict(slot=key,status=x['status'],primary=d['state'],same_sha=True)
        if x['status']!='confirmed':
            rows.append(result)
            continue
        assert d['state']=='document'
        assert d['pages']==x['pages'] and d['empty']==x['missing_pages']
        for field in ('created','modified'):
            assert pdf_time(d[field]).isoformat()==x[field],(key,field)
        assert x['reversed']=='False' and d['order']=='ok'
        a=[r for r in ev if r['slot']==key and r['event']=='window_candidate']
        dates={r['dates'].split('/')[0] for r in a}
        explicit=[r for r in a if r['dates'].endswith('/explicit')]
        assert dates=={y['window_end']} and explicit and y['status']=='explicit',(key,dates)
        pages={r['page'] for r in explicit}
        assert set(y['page'].split('|')) & pages,(key,pages,y['page'])
        date=dt.date.fromisoformat(y['window_end'])
        for field,lag in [('created','creation_days'),('modified','modification_days')]:
            assert (dt.date.fromisoformat(x[field][:10])-date).days==int(y[lag])
        rows.append(dict(**result,pages=x['pages'],end=str(date),page=y['page'],
                         created_days=y['creation_days'],modified_days=y['modification_days']))
    return rows


def main():
    own=index(load(HERE/'slots.csv'))
    ev=load(HERE/'events.csv')
    assert list(own)==SLOTS and len({d['sha'] for d in own.values()})==72
    assert sum(x['sample']=='same' for x in own.values())==7
    first=compare_docs(own,ev,'')
    second=compare_docs(index(load(HERE/'seasonal_slots.csv')),load(HERE/'seasonal_events.csv'),'seasonal_')
    for prefix,rows in [('',first),('seasonal_',second)]:
        print(prefix,len(rows),Counter(r['status'] for r in rows),sum(int(r.get('pages',0)) for r in rows))
        path=HERE/(prefix+'comparison.csv')
        if not path.exists():
            with path.open('x') as out:
                w=csv.DictWriter(out,fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
    matches=load(FOLDER/'evidence.csv')
    for ref in matches:
        marked=[r for r in ev if all(r[k]==ref[k] for k in ('slot','page')) and ref['day']+'/explicit' in r['dates']]
        assert marked and any(x['kind']=='title_date' or x['event']=='edition_candidate' for x in marked)
    assert len(matches)==8
    print('Verified all eight day+page occurrences. No timestamp assertion.')


if __name__=='__main__':
    main()
