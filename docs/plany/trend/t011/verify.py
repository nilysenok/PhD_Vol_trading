"""Offline publication checks for T-011. No model or market access."""
import csv
import json
import re
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from accept import HERE,sha,accept,R50


def require(ok,where):
    if not ok: raise ValueError(where)


def read(p):
    return json.loads((HERE/p).read_text())


def verify():
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        require(sha(HERE/name)==digest,name)
    for p in list(HERE.glob('*.md'))+list(HERE.glob('R*/*.md')):
        s=p.read_text()
        for code in s.split('```')[1::2]:
            require(max(map(len,code.splitlines()),default=0)<=60,p)
        for link in re.findall(r'\]\(([^)#]+)\)',s):
            require((p.parent/link).exists(),link)
    for folder in ('peer','account_audit'):
        for name,digest in read(folder+'/MANIFEST.json')['files'].items():
            f=HERE/folder/name
            if folder=='account_audit' and name=='RESULT.json':
                f=f.parent/'history'/(digest+'.json')
            require(sha(f)==digest,f)
    periods=json.loads((R50/'RESULT.json').read_text())['periods']
    file=R50/'S4.parquet'
    base=accept(periods,file,True)
    require(base==read('decision.json')['control'] and base['passed']==15 and not base['stop'],'131')
    periods['2022_2025']['S3']['ret_calendar']=16.4
    require(accept(periods,file,True)['stop'],'positive control')
    check=read('account_audit/RESULT.json')
    require(check['candidates_checked']==27 and check['max_daily_error']<1e-10,'trade audit')
    with (HERE/'attempts.csv').open() as f: rows=list(csv.DictReader(f))
    require(len(rows)==27 and [int(r['attempt']) for r in rows]==list(range(2775,2802)),'ledger')
    require([r['id'] for r in rows]==[x['candidate'] for x in check['candidates']],'audit order')
    for r in rows:
        key=r['id']
        n=key[:2]
        x=read(f'R{n}/result.json')[key]
        b=read(f'peer/{n}.json')['candidates'][key]
        require(sha(HERE/f'R{n}/{key}.parquet')==x['sha256']==b['sha256'],key)
        require(r['opened']=='False' and 'bootstrap' in x['fail'] and not b['bootstrap']['positive'],key)
        for h in ('h1','h2','full'):
            require(abs(b['metrics'][h]['ret_delta']-x['metrics'][h]['dr'])<1e-10,key+h)
    with ZipFile(HERE/'S3_S4_T011.xlsx') as book:
        require(book.testzip() is None,'xlsx')
        for i in range(1,7):
            xml=ET.fromstring(book.read(f'xl/worksheets/sheet{i}.xml'))
            require(len(xml.findall('.//{*}row'))==(20 if i==1 else 31),i)
            require(xml.find('{*}autoFilter') is not None,i)
    print('PASS 15/16, 9 rounds, 27 accounting checks, 27 gate refusals, 0 new openings, 6 sheets')


if __name__=='__main__':verify()
