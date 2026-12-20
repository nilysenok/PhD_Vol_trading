"""Frozen source selection and reproducible offline catalog. No network or market data."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from html import escape, unescape
from io import StringIO
import json
import re
import unicodedata
from urllib.parse import urlparse
if __package__:
    from .metadata import HERE, doi, manuscript, stored, works
else:
    from metadata import HERE, doi, manuscript, stored, works

SKIP={'S2/10':{4,20,30,32,38},'S3/07':{37},'S5/02':{19,20,22,23,31,37,39},'S6/02':{9,15,21,22,23,24,28,31}}
ALIASES={'S2-04':'prior','S2-32':'prior','S2-20':'S6-05','S2-30':'S6-18','S2-38':'S3-25',
         'S3-37':'S2-37','S5-19':'S2-33','S5-20':'S2-32','S5-22':'S2-28','S5-23':'S2-31',
         'S5-31':'S2-16','S5-37':'S3-29','S5-39':'S2-09','S6-09':'S5-05','S6-15':'S5-06',
         'S6-21':'S5-02','S6-22':'S5-03','S6-23':'S5-04','S6-24':'S5-33','S6-28':'S5-07','S6-31':'S2-16'}
TAGS={
    'S2':{
        'Возврат и информация':'1 2 3 6 7 8 9 10 17',
        'Давление и ликвидность':'11 12 13 14 15 18 19 21 R1 R2 R3 R4 R5',
        'Парные отклонения и срок':'22 23 24 25 26 27 40',
        'Ночь и открытие':'28 29 31 33',
        'Затраты и спред':'5 16 34 35',
        'Риск и статистика':'36 37 39'},
    'S3':{
        'Длительность тренда':'1 2 3 5 6 7 8 9 24 31 34 R1',
        'Риск и просадка':'4 10 11 32 33',
        'Состав движения':'12 13 14 15 16 17 18 19 20 21 22 23',
        'Затраты и оборот':'26 27 28 30',
        'Риск и статистика':'25 29 35 36 38 39 40'},
    'S5':{
        'Уровни и пробой':'1 2 3 4 5 6 7 8 9 10 11 12 14 15 R1 R2 R3',
        'Аукцион и календарь':'13 16 17 18 24 25 R4 R5 R6 R7',
        'Дневное движение':'21 26 27 28 29',
        'Затраты и оборот':'30 32 33',
        'Риск и статистика':'34 35 36 38 40'},
    'S6':{
        'VWAP и исполнение':'1 2 3 4 R1 R2 R3',
        'Дневное движение':'6 7 8 10 11 25 30',
        'Профиль оборота':'12 13 14 20 35 37',
        'Давление и ликвидность':'5 16 17 18 19 29 32 33 34 R5 R8',
        'Совместный риск':'36 38 39 40 R4 R6 R7',
        'Риск и статистика':'26 27'}}
LABELS={'market':'Рынок','period':'Период','mechanism':'Механизм','formula':'Математическая запись',
        'features':'Признаки','entry':'Вход или наблюдение','exit':'Выход или горизонт','risk':'Риск',
        'result':'Результат','limits':'Ограничения','moex':'Применимость к MOEX',
        'hypothesis':'Новая гипотеза','novelty':'Отличие от предыдущих опытов','locator':'Изученный фрагмент'}
SCOPE={'full':'Полнотекстовый источник','partial':'Отдельные разделы','abstract':'Только аннотация'}
PINS={'S3-21','S3-22'}
DATED={'S2-37','S3-37','S3-33'}
COLS={'title','authors','year','url','evidence',*LABELS}


def check(v,key):
    if not v:
        raise ValueError(key)


def flat(t):
    s=unicodedata.normalize('NFKD',unescape(unescape(re.sub('<[^>]*>','',t))).casefold())
    return re.sub('[^0-9a-zа-я]','',s)


def key(s,n):
    return s+'-'+('R' if 'R' in n else '')+str(int(n.lstrip('R'))).zfill(2)


def links(t):
    return [s.rstrip('.,;') for s in re.findall(r'https?://[^\s<>]+',t)]


def distill(records):
    seen={}
    for i,r in records.items():
        check(set(r)==COLS and all(isinstance(s,str) and s.strip() for s in r.values()),i)
        check(r['evidence'] in SCOPE and links(r['locator']) and re.fullmatch('[0-9]{4}',r['year']),i)
        for k in {r['url'],*links(r['locator'])}:
            parsed=urlparse(k)
            check(parsed.scheme in ('http','https') and parsed.hostname,i)
            addr=k.lower().split('#')[0].replace('arxiv.org/abs/','arxiv.org/pdf/')
            check(seen.setdefault(addr,i)==i,'same source '+i+' '+addr)
        for k in {flat(r['title']),doi(r) or r['url'],manuscript(r) or r['url']}:
            check(seen.setdefault(k,i)==i,'duplicate '+i)


def select():
    assigned={}
    for s,groups in TAGS.items():
        for label,numbers in groups.items():
            for n in numbers.split():
                i=key(s,n)
                check(i not in assigned,i)
                assigned[i]=label
    md=stored()
    raw,chosen={},{}
    for path,n,r in works():
        wave=path.parent.as_posix()
        if wave not in SKIP:
            continue
        reserve=path.stem=='reserve'
        i=key(path.parts[0],('R' if reserve else '')+str(n))
        check(i not in raw,i)
        raw[i]=(r,str(path),n)
        if doi(r):
            met=md[doi(r)]
            check(i in PINS or flat(r['title'])==flat(met['title']),i+' title')
            check(i in DATED or int(r['year']) in met['dates'].values(),i+' year')
        alt=manuscript(r)
        if alt:
            title=flat(md[alt]['title']).replace('towards','toward')
            if i=='S6-25':
                check(alt=='10.48550/arxiv.1811.06766' and md[alt]['author']==md[doi(r)]['author'],i)
            else:
                check(title==flat(r['title']).replace('towards','toward'),i+' manuscript')
        selected=n<=len(SKIP[wave]) if reserve else n not in SKIP[wave]
        if selected:
            chosen[i]=r
        elif not reserve:
            check(i in ALIASES,i)
    check(set(chosen)==set(assigned),'unmapped '+str(set(chosen)^set(assigned)))
    for i,j in ALIASES.items():
        check(i not in chosen,i)
        if j!='prior':
            a,b=raw[i][0],raw[j][0]
            check(flat(a['title'])==flat(b['title']) or doi(a) and doi(a)==doi(b),i+' version')
    check(Counter(k[:2] for k in chosen)==dict.fromkeys(TAGS,40),'sizes')
    distill(chosen)
    return raw,chosen,assigned


def index(raw,chosen,tags):
    out=StringIO(newline='')
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['id','file','line','status','topic','source','year','scope','title','sha256'])
    for i,(r,f,n) in sorted(raw.items()):
        h=sha256(json.dumps(r,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        writer.writerow([i,f,n,'included' if i in chosen else ALIASES.get(i,'reserve'),
                         tags.get(i,''),r['url'],r['year'],r['evidence'],r['title'],h])
    return out.getvalue()


def hyperlink(t):
    for k in links(t):
        before,t=t.split(k,1)
        yield escape(before)+'<a href="'+escape(k)+'">'+escape(k)+'</a>'
    yield escape(t)


def page(chosen,tags):
    def options(group):
        return ''.join('<option>'+escape(k)+'</option>' for k in group)
    start=(HERE/'catalog_template.html').read_text()
    start=start.replace('@@topics@@',options(sorted(set(tags.values())))).replace('@@scope@@',options(SCOPE.values()))
    parts=[]
    for i,r in sorted(chosen.items()):
        title=escape(r['title'])
        scope=SCOPE[r['evidence']]
        line=''.join('<dt>'+v+'</dt><dd>'+''.join(hyperlink(r[k]))+'</dd>' for k,v in LABELS.items())
        parts.append(f'<details id="{i}" data-topic="{tags[i]}" data-scope="{scope}"><summary>'
                     f'<small>{i} · {tags[i]} · {scope}</small><b>{title}</b>'
                     f'<span>{escape(r["authors"])} · {r["year"]}</span></summary>'
                     f'<a href="{escape(r["url"])}">Открыть источник ↗</a><dl>{line}</dl></details>')
    return start.replace('@@cards@@','\n'.join(parts))


def main(write=False):
    raw,chosen,tags=select()
    for name,value in [('registry.csv',index(raw,chosen,tags)),('catalog.html',page(chosen,tags))]:
        dest=HERE/name
        if write:
            dest.write_text(value)
        check(dest.read_text()==value,name)
    print('Проверено',len(raw),'включено',len(chosen),'по DOI',sum(bool(doi(r)) for r in chosen.values()))
    for s in TAGS:
        group=[r for k,r in chosen.items() if k.startswith(s)]
        print(s,len(group),dict(Counter(r['evidence'] for r in group)))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--write',action='store_true')
    main(args.parse_args().write)
