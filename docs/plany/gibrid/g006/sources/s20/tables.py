"""Offline materialization; no contact with the server."""
import csv, json, re
from pathlib import Path
from scan import urls

def write(file,rows,keys):
    with open(file,'x',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=keys.split(),extrasaction='ignore')
        out.writeheader();out.writerows(rows)

def klass(name):
    for k in ('PREF','COMMON','GDR','ADR','DR','ORD','PFD','PREFS'):
        if re.search(r'\b'+k+r'\b',name):return k
    return 'not_explicit'

def russian(r):
    names=[]
    if r['status']!='pdf':return 'unknown',names
    sections=r.get('russia',[])
    summaries=[x for x in r.get('summary',[]) if re.fullmatch(r'RUSSIA [0-9]+ [0-9]+',x[1])]
    if not sections and not summaries:return 'not_found_in_text',names
    if len(sections)!=1 or len(summaries)!=1:return 'inspect',names
    page,lines=sections[0]
    if not lines:return 'inspect',names
    if [q[1] for q in lines[0][1]]!=['Additions','Deletions']:return 'inspect',names
    right=lines[0][1][1][0]
    for y,parts in lines[1:]:
        if ' '.join(x[1] for x in parts) in ('AMERICAS','EUROPE','ASIA PACIFIC','MIDDLE EAST','AFRICA'):break
        for direction in ['add','remove']:
            name=' '.join(w for x,w in parts if (x>=right-1)==(direction=='remove'))
            if name and name!='None':
                names.append(dict(period=r['period'],kind=r['kind'],page=page,y=y,direction=direction,name=name,explicit_class=klass(name)))
    counts=' '.join(str(sum(x['direction']==d for x in names)) for d in ['add','remove'])
    return ('text_and_totals' if summaries[0][1]=='RUSSIA '+counts else 'inspect'),names

def inputs():
    result={}
    for file in ('scan.jsonl','second.jsonl','covers.jsonl'):
        if not Path(file).exists():continue
        for line in Path(file).read_text().splitlines():
            r=json.loads(line)
            if r['status']!='not_checked_after_stop' or r['url'] not in result:result[r['url']]=r
    assert list(result)==[u for _,_,u in urls()]
    return list(result.values())
def main():
    allrows=inputs()
    assert len(allrows)==52
    docs,notices=allrows[:48],allrows[48:]
    records=[]
    for r in docs:
        r['ru_status'],names=russian(r)
        records.extend(names)
        r['confirmed_file_version']='no'
        r['first_release_minute']='unverified'
        r['all_revisions']='unknown'
        if r['ru_status']=='inspect':print('inspect',r['period'],r['kind'],r.get('summary'),r.get('russia'))
    write('inventory.csv',docs,'period kind url status checked_utc http location error size sha256 pages created modified date close ru_status summary check_revision first_release_minute confirmed_file_version all_revisions')
    write('names.csv',records,'period kind page y direction name explicit_class')
    write('notices.csv',notices,'period kind url status checked_utc http location error size sha256 notice_stamp posted withdrawal')
if __name__=='__main__':main()
