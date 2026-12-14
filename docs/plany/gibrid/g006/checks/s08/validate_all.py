"""Read-only comparison with original and seasonal metadata ledgers."""
from compare import index,dt,Counter
from followup import *
from fetch import KNOWN


def main():
    guard()
    items=index(load(HERE/'cover_matrix.csv'))
    all_refs=index(load(FOLDER/'documents.csv'))
    all_refs.update(index(load(FOLDER/'seasonal_documents.csv')))
    windows=index(load(FOLDER/'windows.csv'))
    windows.update(index(load(FOLDER/'seasonal_windows.csv')))
    assert list(all_refs)==list(items)==list(windows)==SLOTS
    logs=load(HERE/'cover_matrix_http.csv')
    tags=load(HERE/'cover_matrix_events.csv')
    assert set(r['slot'] for r in logs)==set(SLOTS)
    assert len({r['sha'] for r in items.values()})==72
    results=[]
    for k,item in items.items():
        doc=all_refs[k]
        ref=windows[k]
        history=[r for r in logs if r['slot']==k]
        assert [int(r['attempt']) for r in history] in ([1],[1,2])
        assert history[-1]['status']=='200'
        if len(history)>1:
            assert history[0]['status']=='network' or history[0]['status'].startswith('5')
        assert all(r['url']==BASE+names(k)[0] for r in history)
        if item['heading']=='unconfirmed':
            assert not item['pages'] and doc['sha256']==item['sha']
            print(k,'unconfirmed')
            continue
        assert item['heading'] in ('standard','summer','winter'),k
        assert item['month_top']=='True' and float(item['title_y'])<.5
        assert doc['sha256']==item['sha']
        assert item['pages']==doc['pages'] and doc['empty']==item['missing_pages']==''
        assert item['reversed']=='False'
        assert item['window_end']==ref['window_end'] and ref['status']=='explicit'
        assert set(item['window_pages'].split('|'))&set(ref['page'].split('|'))
        end=dt.date.fromisoformat(item['window_end'])
        for col,lag in [('modified','modification_days'),('created','creation_days')]:
            t=pdf_time(doc[col])
            assert t.isoformat()==item[col] and t.tzinfo
            assert (t.date()-end).days==int(ref[lag])
        if names(k)[0] in KNOWN:
            assert item['sha']==KNOWN[names(k)[0]]
        documents={r['dates'].split('/')[0] for r in tags if r['slot']==k and r['event']=='window_candidate'}
        assert documents=={str(end)}
        results.append(dict(slot=k,heading=item['heading'],later=bool(item['later_standard']),
                            lower=any(float(f)>=.5 for f in item['later_standard'].split('|') if f),
                            pages=item['pages'],window_end=str(end),explicit_page=item['window_pages'],
                            creation_days=ref['creation_days'],modification_days=ref['modification_days']))
    print('S08-Mб covers and dates',Counter(r['heading'] for r in results))
    for r in results:
        if r['heading']!='standard':
            print(r['slot'],r['heading'],r['later'],r['lower'],r['window_end'],r['explicit_page'])
    for year in range(2014,2020):
        group=[r for r in results if r['slot'].startswith(str(year))]
        print(year,len(group),sum(int(r['pages']) for r in group),Counter(r['heading'] for r in group))
    print('pages',sum(int(r['pages']) for r in results))
    for field in ('creation_days','modification_days'):
        vals=[int(r[field]) for r in results]
        print(field,min(vals),max(vals))
    ref=load(FOLDER/'evidence.csv')
    for r in ref:
        a=[x for x in tags if x['slot']==r['slot'] and x['page']==r['page'] and
           (x['kind']=='title_date' or x['event']=='edition_candidate') and r['day']+'/explicit' in x['dates']]
        assert a
    edits={r['kind']:dt.date.fromisoformat(r['day']) for r in ref if r['kind'].startswith('fragment')}
    assert (edits['fragment_edit']-edits['fragment_first']).days==2
    print('Date-page evidence',len(ref),'fragment days 2')
    output=HERE/'cover_verification.csv'
    if not output.exists():
        with output.open('x') as out:
            w=csv.DictWriter(out,fieldnames=results[0])
            w.writeheader()
            w.writerows(results)


if __name__=='__main__':
    main()
