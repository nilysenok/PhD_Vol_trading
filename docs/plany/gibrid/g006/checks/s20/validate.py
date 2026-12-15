import json,re,hashlib,csv,sys
from pathlib import Path
from datetime import datetime
from collections import Counter
from inventory import links

def iso(x):
    return datetime.strptime(x.strip(),'%B %d, %Y').date().isoformat()
def classify(name):
    for form,pattern in (('PREF',r'\bPREF'),('COMMON',r'\b(?:COMMON|ORD)\b'),('GDR',r'\bGDR'),('ADR',r'\bADR'),('DR',r'\bDR\b')):
        if re.search(pattern,name):return form
    return 'unspecified'
def check(r,m):
    k=r['id']
    assert links[k]==r['url']==r['url2']
    assert len(r['sha'])==64
    h=m['headers']
    name='SMALL CAP' if k.endswith('SC') else 'STANDARD'
    assert re.fullmatch('MSCI GLOBAL '+name+' (?:INDICES|INDEXES)',h[1]),(k,h[1])
    date=iso(h[0].removeprefix('Geneva, '))
    settlement=iso(h[3].split('close of ')[1].rstrip('.'))
    assert date[:7]==settlement[:7]==k[:7] and date<=settlement,(k,h)
    events=[]
    sec=[s for s in m['sections'] if s['header']=='MSCI RUSSIA INDEX']
    assert len(sec)==len(m['summary'])<=1,(k,m['summary'],m['sections'])
    for s in sec:
        assert s['columns']==[0,40],s
        last=None
        for y,left,right in s['rows']:
            if left=='AMERICAS' and not right:
                assert last is not None and last-y>20
                break
            if last is not None:assert 9.5<last-y<9.7,(k,last,y)
            last=y
            for side,nm in [('ADD',left),('DELETE',right)]:
                if nm and nm.upper()!='NONE':
                    events.append(dict(id=k,page=s['page'],baseline=y,side=side,label=nm,form=classify(nm)))
        counts=Counter(e['side'] for e in events)
        assert [1,counts['ADD'],counts['DELETE']]==m['summary'][0],(k,counts,s)
    return dict(id=k,document_date=date,planned_close=settlement,pages=m['pages'],title=h[1],
              section_page=sec[0]['page'] if sec else None,add=m['summary'][0][1] if sec else None,
              delete=m['summary'][0][2] if sec else None,first_release_time='unverified',
              revision_history='unverified',sha=r['sha'],url=r['url']),events

def output(name,rows):
    with open(name,'x') as out:
        wr=csv.DictWriter(out,list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def main(path):
    logs=list(map(json.loads,open(path)))
    req={r['id']:r for r in logs if 'status' in r}
    meta={r['id']:r['metadata'] for r in logs if 'metadata' in r}
    assert list(req)==list(links)
    assert all(r['status']==200 for r in req.values())
    assert len(req)==len(meta)==52 and len(logs)==104
    docs=[]; ev=[]
    for k in links:
        if 'msg' in k:continue
        d,e=check(req[k],meta[k])
        docs.append(d);ev.extend(e)
    assert len(docs)==48 and meta['2019-11-ST']['artgo']==[3]
    assert len({(d['id'][:7],d['document_date'],d['planned_close']) for d in docs})==24
    assert req['2014-05-SC']['sha']==json.load(open('probe_2014-05-SC.json'))['sha']
    print('PASS 52 URL, 48 titles, paired dates, sections, geometry and counts')
    print('pages',sum(d['pages'] for d in docs))
    print('sections',Counter(d['id'][-2:] for d in docs if d['section_page']))
    print('actions',Counter((e['id'][-2:],e['side']) for e in ev))
    print('class marks',Counter(e['form'] for e in ev))
    output('dates.csv',docs);output('events.csv',ev)

if __name__=='__main__':main(sys.argv[1])
