from validate import *

base=Path('../../sources/s20')
def read(p):
    with open(p) as f:return list(csv.DictReader(f))

def norm(k):
    return datetime.strptime(k[:7],'%Y-%m').strftime('%b%y'),k[-2:]
def main():
    ours={x['url']:x for x in read('dates.csv')}
    initial=read(base/'inventory.csv')
    assert set(ours)=={r['url'] for r in initial} and len(initial)==48
    retry=read(base/'supplement.csv')
    assert {r['url'] for r in retry}=={r['url'] for r in initial if not r['sha256']}
    primary={r['url']:r for r in initial+retry if r['sha256']}
    joined=set()
    missing=set()
    for url,d in ours.items():
        key=norm(d['id'])
        if url not in primary:
            print('not independently replicated by other reader',key,d['id'])
            missing.add(key)
            continue
        r=primary[url]
        assert key==(r['period'],r['kind'])
        assert (r['sha256'],r['date'],iso(r['close']),r['pages'])==(d['sha'],d['document_date'],d['planned_close'],d['pages']),key
        assert (r['ru_status']=='text_and_totals')==bool(d['section_page']),(key,d,r)
        assert r['confirmed_file_version']=='no' and r['all_revisions']=='unknown'
        joined.add(key)
    print('shared PDF SHA/date/pages/section PASS',len(joined))
    def k1(e):
        return (*norm(e['id']),e['page'],{'ADD':'add','DELETE':'remove'}[e['side']],e['label'],'not_explicit' if e['form']=='unspecified' else e['form'])
    def k2(e):
        return tuple(e[f] for f in ('period','kind','page','direction','name','explicit_class'))
    l=[k1(e) for e in read('events.csv')]
    a=Counter(x for x in l if x[:2] in joined)
    b=Counter(k2(e) for e in read(base/'names.csv')+read(base/'extra_names.csv'))
    assert a==b,(a-b,b-a)
    print('shared name/page/column/class PASS',sum(a.values()))
    print('outstanding',Counter(x[:2] for x in l if x[:2] in missing))
    times=list(map(json.loads,open('review_time.jsonl')))
    notices={r['url']:r for r in read(base/'notices.csv')}
    assert len(notices)==4
    for r,m in zip(times[::2],times[1::2]):
        n=notices[r['url']]
        assert r['sha']==n['sha256'] and n['notice_stamp'] in m['timestamps'],m
        assert n['posted']==str(m['posted']) and n['withdrawal']==str(m['withdrawal']),(n,m)
    print('notice SHA/time/posted/withdrawal PASS',len(notices))
if __name__=='__main__':main()
def availability():
    rows=read(base/'publication.csv')
    known={norm(r['id']) for r in read('dates.csv')}
    assert len(rows)==len(known)==48 and {(r['period'],r['kind']) for r in rows}==known
    for r in rows:
        month=r['period']
        assert r['admitted']=='no' and r['cancellation_history']=='not_established'
        assert r['plan_document']==(links['2019-msg-1'] if month=='Nov19' else '')
        if month in ('May19','Nov19'):
            k='2019-msg-3' if month=='May19' else '2019-msg-2'
            assert r['coverage']=='confirmed_posting_not_original_pdf'
            assert r['results_document']==links[k]
            assert r['as_reported'] in next(v['timestamps'] for v in map(json.loads,open('review_time.jsonl')) if v['id']==k and 'timestamps' in v)
        else:
            assert r['coverage']=='no_bound_in_primary_scan'
            assert not r['results_document'] and not r['as_reported']
    print('48 slots time coverage PASS: four indirect, 44 no bound, zero admitted')
if __name__=='__main__':availability()
