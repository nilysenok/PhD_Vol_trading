"""Read only local fixed first pass by independent reviewer, plus S20-A1."""
import datetime,collections,csv,json
from pathlib import Path
other=Path('../../checks/s20')
def rows(name):
    with open(name,encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def index(r):
    return datetime.datetime.strptime(r['period'],'%b%y').strftime('%Y-%m-')+r['kind']
def own_event(x):
    return (index(x),x['page'],{'add':'ADD','remove':'DELETE'}[x['direction']],x['name'],x['explicit_class'].replace('not_explicit','unspecified'))
review={r['url']:r for r in rows(other/'dates.csv')}
notices={r['url']:r for r in map(json.loads,(other/'series01.jsonl').read_text().splitlines()) if 'url' in r}
assert len(review)==48 and len(notices)==52
for r in rows('notices.csv'):
    assert r['sha256']==notices[r['url']]['sha']
print('notice hashes PASS',len(rows('notices.csv')))
for phase,docfile,namesfile in [('first','inventory.csv','names.csv'),('A1','supplement.csv','extra_names.csv')]:
    valid=set()
    for r in rows(docfile):
        x=review[r['url']]
        assert x['id']==index(r)
        if r['status']!='pdf':
            print(phase,'unconfirmed by primary',index(r),r['status'])
            continue
        assert x['sha']==r['sha256']==notices[r['url']]['sha']
        assert x['document_date']==r['date'] and x['pages']==r['pages']
        assert x['planned_close']==datetime.datetime.strptime(r['close'],'%B %d, %Y').date().isoformat()
        assert bool(x['section_page'])==(r['ru_status']=='text_and_totals')
        valid.add(x['id'])
    ours=collections.Counter(own_event(x) for x in rows(namesfile))
    theirs=collections.Counter((x['id'],x['page'],x['side'],x['label'],x['form']) for x in rows(other/'events.csv') if x['id'] in valid)
    if ours!=theirs:
        print('only ours',ours-theirs)
        print('only theirs',theirs-ours)
    assert ours==theirs
    print(phase,'exactly matched PDF files',len(valid),'lines',sum(ours.values()))
