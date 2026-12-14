"""Closed R metadata projection. Never render untrusted field contents."""
from collections import Counter
import csv
import io
import json
import math
import re

HEADER = 'n opisanie_ili_pravilo R_sharpe_ew R1_sharpe_ew R2_sharpe_ew R_dohodnost_pct R_prosadka_pct R_dolya_pribylnyh_dnej_pct'.split()
METRICS = 'sharpe_ew sharpe_ew_252 dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct ekspoziciya_pct sdelok_vhodov_v_god n_dnej vhodov'.split()
FIELDS = ('v nomer vremya krug kartochka nomer_v_kartochke strategiya hash opisanie'.split()
          + [w+'_'+m for w in ('R','R1','R2') for m in METRICS]
          + 'R_mera pustoj dopushchen povtor_stroki sha_koda klyuch_vhodov R_skos R_kurtosis'.split())
MASK = r'prosmotry_(?:c[0-9]+[a-z0-9_]*|unit_replay_C100_102|r39_author|r39_independent|s5_1734_frozen_R|s5_1734_frozen_R_independent|legacy_check_bound_20261211)_S[56]\.csv'
CATEGORIES = dict(tf='H1 M10',tf_sobytij='M30',rezhim='otskok proboj',storony='obe long',
                  ves='1/17 1/N',sila_po='otkl obem',urovni_vid='klass fibo kamarilya vudi',
                  urovni_period='den ned mes',vwap='den ned mes',filtr_rynok='po_storone vyshe',
                  filtr_trend='po_trendu protiv')
POSITIVE = 'filtr_obem stop_atr cel_atr stop_pct predel_ubytka_dnya_pct maks_barov derzhat_dnej'.split()
PRESENCE = ('vybor vtoroe portfel vyhod_okno vyhod_rost vyhod_plyus ryad_signala otbor_bumag ves_atr '
            'chast_vyhod propusk_indeks propusk_pered_pereryvom filtr_obem_vremya filtr_shirina dopusk_bumagi').split()
TIME = r'(?:[01][0-9]|2[0-3]):[0-5][0-9]'
EARLY = {25:'RETURN',26:'WEIGHT',29:'EXIT_RETURN',31:'MIX',34:'SIZE',36:'RATE',39:'LEADER',
         41:'PAUSE',53:'EXIT',54:'RELATIVE_EXIT',55:'PATH',56:'PATH',73:'UNIVERSE',
         97:'UNIVERSE',98:'UNIVERSE',76:'DELAY'}
def pairs(xs,ys,strict):
    if strict and len(xs)!=len(ys):
        raise ValueError("LENGTH")
    return zip(xs,ys)


ROUND = dict(pairs([n for n in range(100,122) if n not in (108,111)],
                 ('VOLUME FLOW HOLD ENTRY EXIT CONTINUE MIX RETURN UNKNOWN FIRST CONFIRM TRANSFER VOTE '
                  'POST SPEED ORDER SIDES EVENING LARGE SIZE').split(),strict=True))
LATE = {124:('EARLY REPLACE PRENIGHT','- - Б МБ МБ ГМБ'),
        125:('ABSORB GAP_RECLAIM OPENFLOW','ШГБ ШГБ ШГБ ШГМБ ШГМБ ШГМБ'),
        126:('TWO_CLOSE DOWN_RECLAIM GROUP_BOUNCE','Б - - МПБ МБ МБ'),
        128:('LOSS PAIR WAIT','- - МБ')}


def require(ok,code='FORMAT'):
    if not ok:
        raise ValueError(code)


def unique(items):
    obj = dict(items)
    require(len(items)==len(obj),'DUPLICATE')
    return obj


def invalid(_):
    raise ValueError('CONSTANT')


def positive(x):
    return type(x) in (float,int) and math.isfinite(x) and x>0


def project(text,strategy):
    try:
        fields = json.loads(text,object_pairs_hook=unique,parse_constant=invalid)
        require(type(fields) is dict)
        result = {}
        for k in (*CATEGORIES,'urovni','perenos','podtverzhdenie','vyhod_uroven','top_n','predel_nochi',
                  'vhod_s','vremya_vyhoda','okno_vhoda',*POSITIVE,'razmer',*PRESENCE):
            v = fields.get(k)
            if v is None:
                continue
            if k in CATEGORIES:
                require(v in CATEGORIES[k].split())
            elif k=='urovni':
                require(type(v) is list and len(set(v))==len(v) and set(v)<=set('S3 S2 S1 P R1 R2 R3'.split()))
            elif k in ('perenos','podtverzhdenie','vyhod_uroven'):
                require(type(v) is bool)
            elif k in ('top_n','predel_nochi'):
                require(type(v) is int and 1<=v<=17)
            elif k in ('vhod_s','vremya_vyhoda'):
                require(re.fullmatch(TIME,v))
            elif k=='okno_vhoda':
                require(type(v) is list and len(v)==2 and all(re.fullmatch(TIME,x) for x in v) and v[0]<v[1])
            elif k in POSITIVE:
                require(positive(v))
                v = True
            elif k=='razmer':
                require(positive(v) and v<=1)
                v = 'FULL' if v==1 else 'PART'
            else:
                v = 'PRESENT'
            result[k] = v
    except (ValueError,TypeError,OverflowError,RecursionError):
        return None
    require(fields.get('strategiya')==strategy,'STRATEGY')
    return result


def reader(payload,head):
    stream = csv.reader(io.StringIO(payload.decode('utf-8'),newline=''),strict=True)
    require(next(stream,None)==head,'HEADER')
    return enumerate(stream,2)


def number(s):
    require(re.fullmatch('[0-9]+',s),'ID')
    return int(s)


def flag(s):
    require(s in ('','0','1'),'FLAG')
    return int(s) if s else None


def registry(payload,counts,expected=((1034,213),(888,203))):
    totals,out,seen,last = Counter(),{},{},0
    for i,r in reader(payload,FIELDS):
        if not r:
            continue
        require(len(r)==len(FIELDS),'SIZE')
        strategy = r[FIELDS.index('strategiya')]
        if strategy not in ('S5','S6'):
            continue
        n = r[FIELDS.index('krug')]
        totals[n+'/'+strategy] += 1
        if number(n)>=100:
            continue
        row = dict(zip(FIELDS,r))
        key = number(row['nomer'])
        require(key>last,'ORDER')
        last = key
        h = row['hash']
        require(re.fullmatch('[0-9a-f]{16}',h),'HASH')
        text = row['opisanie']
        first,original = seen.setdefault((strategy,h),(key,text))
        parent = number(row['povtor_stroki']) if row['povtor_stroki'] else None
        require(parent==(None if first==key else first),'PARENT')
        ops = project(text,strategy)
        item = dict(record=i,krug=int(n),slot=number(row['nomer_v_kartochke']),strategy=strategy,
                    hash=h,parent=parent,first=first,changed=text!=original,empty=flag(row['pustoj']),
                    legacy_admit=flag(row['dopushchen']),ops=ops)
        item['class'] = {'proboj':'BREAK','otskok':'BOUNCE'}.get((ops or {}).get('rezhim'),'UNKNOWN')
        out[str(key)] = item
    require(dict(totals)=={k:v[0] for k,v in counts.items()},'REGISTRY_INDEX')
    for s,target in pairs(('S5','S6'),expected,strict=True):
        group = [v for v in out.values() if v['strategy']==s]
        require((len(group),sum(v['parent'] is None for v in group))==target,'COVERAGE')
    return out


def log_entry(name,index,payload):
    require(re.fullmatch(MASK,name),'NAME')
    m = re.match('prosmotry_c([0-9]+)(?:_|[a-z])',name)
    n = int(m[1]) if m else None
    strategy = name[-6:-4]
    context = 'UNKNOWN'
    if name==f'prosmotry_c{n}_{strategy}.csv':
        context = 'CENTRES' if n in ROUND or n in LATE else EARLY.get(n,'UNKNOWN')
    out = dict(strategy=strategy,round=n,context=context,status='OK',ranges=[])
    if payload is None:
        out['status'] = 'UNREADABLE' if name in index['unreadable'] else 'HEADER'
        return out
    bad,count = [],0
    spans = out['ranges']
    for i,row in reader(payload,HEADER):
        size = len(row)
        kind = 'ROW' if size==len(HEADER) else 'BAD' if size else 'BLANK'
        if kind=='BAD':
            bad.append([i,size])
        count += int(size>0)
        if spans and spans[-1][2]==kind:
            spans[-1][1] = i
        else:
            spans.append([i,i,kind])
    require(bad==index['malformed'].get(name,[]) and count==index['csv'][name][1],'ROWS')
    return out


def centres(text):
    out = {}
    def add(n,short,topic,failed,economic='UNKNOWN'):
        key = f'C{n}:{short}'
        require(key not in out,'DUPLICATE_ID')
        later = {'C117:S5-3':'CORRELATION','C118:S5-1':'NEIGHBOUR'}.get(
            key,'BLOCKED' if failed or economic!='UNKNOWN' else 'UNKNOWN')
        out[key] = dict(source='retro_centres.md' if n in ROUND else f'c{n}_report.md',
                        scope='ROUND' if n in ROUND else 'VARIANT',failed=failed,economic=economic,
                        later=later,technical='REJECTED' if n==109 else 'UNKNOWN')
        out[key]['class'] = topic
    blocks = re.split(r'^## C([0-9]+)\.',text,flags=re.M)
    require([int(i) for i in blocks[1::2]]==list(ROUND),'ROUNDS')
    all_ids = [f'S{s}-{i}' for s in (5,6) for i in (1,2,3)]
    for n,body in pairs(ROUND,blocks[2::2],strict=True):
        lines = body.split('Центр',1)[1].split('Центр',1)[0].splitlines()[1:]
        values = [row.split() for row in lines if row.strip()]
        require(len(values)==6 and {x[0] for x in values}==set(all_ids),'IDS')
        for row in values:
            require(len(row)==7 and re.fullmatch(r'\+|(?=.)Ш?Г?М?П?Б?',row[-1]),'FAILURES')
            add(n,row[0],ROUND[n],row[-1].replace('+',''))
    for n,(topics,failures) in LATE.items():
        ids = all_ids if n!=128 else ['S5-1','S5-2','S6-1']
        for j,(short,failed) in enumerate(pairs(ids,failures.split(),strict=True)):
            uncertain = ((n==124 and short.endswith('-1')) or (n==125 and short!='S5-2')
                         or (n==128 and short!='S5-1'))
            add(n,short,topics.split()[j%3],failed.replace('-',''),'INCONCLUSIVE' if uncertain else 'FAIL')
    require(len(out)==141,'TOTAL')
    return out


def gaps(reg,logs,cent):
    old = {r['krug'] for r in reg.values()}
    observed = {r['round'] for r in logs.values() if any(x[2]=='ROW' for x in r['ranges'])}
    counts = Counter(k.split(':')[0] for k in cent)
    out = {}
    for n in range(1,130):
        k = f'C{n}'
        status = ('LISTED' if counts[k] else 'STRUCTURAL' if n in (108,111)
                  else 'INDEX_ONLY' if n in old or n in observed else 'UNKNOWN')
        out[k] = dict(status=status,control='REPORTED' if n in LATE else 'UNKNOWN',
                      centres=counts[k],registry=n in old,logs=n in observed)
    return out
