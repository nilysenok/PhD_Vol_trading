"""Verify analysis receipts, roles and artifact digests. No market data or order decoding."""
import json
import re
import sys

from audit_pair01 import HERE, S5_RUN, DAY, ROLES, demand, lines, object_data, read
from audit_s501_keys import audit as check_maps

ROOT = HERE/'S5'
EXTRA = '8d32f922274d1d9448f979e981de02e4f54fd474ab76b11e478a54f16d12bbd8'
STUDY = '9c2aa9cd41bb0c8cdf62f6e35b17972efb49dc3915c8ddb19e24ea3781bbb224'
ACT = '34467ba169c34f20852110a187fc9332c4dadf57091c69f873b20d214c2ecffd'
STEPS = ['input','REF118','E_REF',*DAY,*['E_'+k for k in DAY],'comparisons']
FIELDS = set(('slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units '
              'dividends scores risk moves differences composition known_market delay support '
              'exclusions funnel maxT').split())


def verify(records,root,mode):
    head,tail = records[0],records[-1]
    demand(mode in ('cash','positive','R') and head['mode']==mode and head['num']=='01','mode')
    expected = ['START']+(['STEP']*len(STEPS)+['PUBLISHED'])*2+['SUCCESS']
    demand([r['event'] for r in records]==expected and all(r['calls']==0 for r in records),'sequence')
    demand(head['advance'] is tail['advance'] is False
           and tail['strict_order']==('FAIL' if mode=='R' else 'PASS'),'ordinal verdict')
    demand(head['bound']==64*1024**2 and head['reserve']==(1024 if mode=='R' else 256)*1024**2
           and 0<tail['charged']<=head['bound'],'limit')
    demand(set(tail['maximum'])==FIELDS and all(0<=x<=2e-12 for x in tail['maximum'].values()),
           'tolerance')
    demand({p.name for p in root.iterdir()}==set(ROLES),'role directory')
    charged=1024**2
    layouts=[]
    for i,role in enumerate(ROLES):
        begin=1+i*(len(STEPS)+1)
        section=records[begin:begin+len(STEPS)+1]
        demand([r['book'] for r in section[:-1]]==STEPS and all(r['role']==role for r in section),
               'incomplete role')
        pub=section[-1]
        folder=root/role
        demand(set(pub['files'])==FIELDS and {p.name for p in folder.iterdir()}==
               {f+'.parquet' for f in FIELDS},'inventory')
        layout={}
        for key,f in pub['files'].items():
            path=folder/(key+'.parquet')
            raw=read(path,f['sha256'])
            demand(len(raw)==f['bytes'] and f['charged']>=len(raw) and f['rows']>=0,'file size')
            charged+=f['charged']
            layout[key]=f['rows']
        demand(pub['charged']==charged,'role charge')
        layouts.append(layout)
    demand(layouts[0]==layouts[1] and charged==tail['charged'],'pair')
    return dict(calls=0,files=2*len(FIELDS),rows_per_role=sum(layouts[0].values()),
                maximum=max(tail['maximum'].values()),charged=charged,
                strict_order=tail['strict_order'],advance=False)


def audit(pin):
    packet=object_data(read(ROOT/'audit01/act01.json',ACT))
    approval=object_data(read(ROOT/'study/act01.json',STUDY))
    demand(packet['study']==STUDY and approval['pair']==packet['extra']==EXTRA
           and packet['runs']==approval['runs'] and packet['calls']==approval['calls']==0,'act')
    demand(check_maps(EXTRA)['strict_order']==packet['strict_order']=='FAIL','rank evidence')
    for mode,sha in packet['witness'].items():
        src=ROOT/f'audit01/audit05_{mode}_01.jsonl'
        rows=lines(read(src,sha))
        demand(rows[0]['code']==packet['code'],'synthetic code drift')
        verify(rows,S5_RUN/src.stem,mode)
    log=ROOT/'study/study05_R_01.jsonl'
    rows=lines(read(log,pin))
    first=rows[0]
    demand(first['approval']==approval and first['pin']==STUDY and first['permit']==ACT
           and first['maps']==EXTRA and first['code']==packet['code'],'scope')
    return verify(rows,S5_RUN/log.stem,'R')


if __name__=='__main__':
    pin,=sys.argv[1:]
    demand(re.fullmatch('[a-f0-9]{64}',pin),'receipt SHA')
    print(json.dumps(audit(pin),sort_keys=True))
