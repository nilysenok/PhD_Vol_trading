"""Closed projection and structural counts for the D-212 independent map."""
import csv
import io
import json
import math
import re
from collections import Counter

METRICS = ('sharpe_ew sharpe_ew_252 dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct '
           'ekspoziciya_pct sdelok_vhodov_v_god n_dnej vhodov').split()
HEADER = ('v nomer vremya krug kartochka nomer_v_kartochke strategiya hash opisanie'.split()
          + [f'{w}_{f}' for w in ('R','R1','R2') for f in METRICS]
          + 'R_mera pustoj dopushchen povtor_stroki sha_koda klyuch_vhodov R_skos R_kurtosis'.split())
LOG_HEADER = ('n opisanie_ili_pravilo R_sharpe_ew R1_sharpe_ew R2_sharpe_ew R_dohodnost_pct '
              'R_prosadka_pct R_dolya_pribylnyh_dnej_pct').split()
LOG_NAME = re.compile(r'prosmotry_(?:c[0-9]+[a-z0-9_]*|unit_replay_C100_102|r39_author|r39_independent|'
                      r's5_1734_frozen_R|s5_1734_frozen_R_independent|legacy_check_bound_20261211)_S([56])\.csv')
CONTEXT = {25:'RETURN',26:'WEIGHT',29:'EXIT_RETURN',31:'MIX',34:'SIZE',36:'RATE',39:'LEADER',
           41:'PAUSE',53:'EXIT',54:'RELATIVE_EXIT',55:'PATH',56:'PATH',73:'UNIVERSE',
           97:'UNIVERSE',98:'UNIVERSE',76:'DELAY'}
ENUM = dict(tf=('H1','M10'),tf_sobytij=('M30',),rezhim=('otskok','proboj'),storony=('obe','long'),
            ves=('1/17','1/N'),sila_po=('otkl','obem'),urovni_vid=('klass','fibo','kamarilya','vudi'),
            urovni_period=('den','ned','mes'),vwap=('den','ned','mes'),
            filtr_rynok=('po_storone','vyshe'),filtr_trend=('po_trendu','protiv'))
POSITIVE = 'filtr_obem stop_atr cel_atr stop_pct predel_ubytka_dnya_pct maks_barov derzhat_dnej'.split()
PRESENT = ('vybor vtoroe portfel vyhod_okno vyhod_rost vyhod_plyus ryad_signala otbor_bumag ves_atr '
           'chast_vyhod propusk_indeks propusk_pered_pereryvom filtr_obem_vremya filtr_shirina dopusk_bumagi').split()
CLOCK = re.compile(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]')


class Rejected(Exception):
    """Only fixed failure codes, never field contents."""


def check(ok,code):
    if not ok:
        raise Rejected(code)


def unique(pairs):
    result = {}
    for key,value in pairs:
        check(key not in result,'duplicate_key')
        result[key] = value
    return result


def numeric(text):
    value = float(text)
    check(math.isfinite(value),'not_finite')
    return value


def parse(text):
    return json.loads(text,object_pairs_hook=unique,parse_constant=numeric,parse_float=numeric)


def field(name,value):
    if name in ENUM:
        check(value in ENUM[name],'enum')
    elif name in ('perenos','podtverzhdenie','vyhod_uroven'):
        check(type(value) is bool,'bool')
    elif name in ('top_n','predel_nochi'):
        check(type(value) is int and 1<=value<=17,'int')
    elif name=='urovni':
        check(type(value) is list and all(x in ('S3','S2','S1','P','R1','R2','R3') for x in value)
              and len(value)==len(set(value)),'levels')
    elif name in ('vhod_s','vremya_vyhoda'):
        check(type(value) is str and CLOCK.fullmatch(value),'time')
    elif name=='okno_vhoda':
        check(type(value) is list and len(value)==2 and all(type(x) is str and CLOCK.fullmatch(x)
              for x in value) and value[0]<value[1],'window')
    elif name in POSITIVE or name=='razmer':
        check(type(value) in (float,int) and math.isfinite(value) and value>0,'positive')
        if name=='razmer':
            check(value<=1,'size')
            return 'FULL' if value==1 else 'PART'
        return True
    elif name in PRESENT:
        return 'PRESENT'
    else:
        return None
    return value


def project(text,strategy):
    try:
        raw = parse(text)
        check(type(raw) is dict,'object')
        ops = {}
        for k,v in raw.items():
            if v is not None:
                out = field(k,v)
                if out is not None:
                    ops[k] = out
    except (ValueError,Rejected,RecursionError,OverflowError):
        return None
    check(raw.get('strategiya')==strategy,'strategy')
    return ops


def number(s):
    check(re.fullmatch('[0-9]+',s),'number')
    return int(s)


def flag(s):
    check(s in ('0','1',''),'flag')
    return int(s) if s else None


def records(payload,header):
    rows = csv.reader(io.StringIO(payload.decode('utf-8'),newline=''),strict=True)
    check(next(rows,None)==header,'header')
    yield from enumerate(rows,2)


def registry(payload,index,counts):
    rows,first = {},{}
    n,seen = Counter(),Counter()
    last = 0
    for pos,cells in records(payload,HEADER):
        if not cells:
            continue
        check(len(cells)==len(HEADER),'registry_width')
        r = dict(zip(HEADER,cells))
        strategy = r['strategiya']
        if strategy not in ('S5','S6'):
            continue
        krug = number(r['krug'])
        if krug>=100:
            continue
        nomer = number(r['nomer'])
        check(nomer>last and re.fullmatch('[0-9a-f]{16}',r['hash']),'registry_identity')
        last = nomer
        key = strategy,r['hash']
        description = r['opisanie']
        parent = number(r['povtor_stroki']) if r['povtor_stroki'] else None
        if key not in first:
            first[key] = nomer,description
            seen[strategy] += 1
        origin,text = first[key]
        check(parent==(None if nomer==origin else origin),'parent')
        ops = project(description,strategy)
        label = {'proboj':'BREAK','otskok':'BOUNCE'}.get((ops or {}).get('rezhim'),'UNKNOWN')
        rows[str(nomer)] = dict(record=pos,krug=krug,slot=number(r['nomer_v_kartochke']),strategy=strategy,
            hash=r['hash'],parent=parent,first=origin,changed=description!=text,empty=flag(r['pustoj']),
            legacy_admit=flag(r['dopushchen']),ops=ops,**{'class':label})
        n[r['krug']+'/'+strategy] += 1
    expected = {k:v[0] for k,v in index['registry'].items() if number(k.split('/')[0])<100}
    check(dict(n)==expected,'registry_counts')
    for s,(total,distinct) in counts.items():
        check(sum(v['strategy']==s for v in rows.values())==total and seen[s]==distinct,'first_counts')
    return rows


def log_entry(name,index,payload,centres):
    match = LOG_NAME.fullmatch(name)
    check(match,'filename')
    rnd = re.match('prosmotry_c([0-9]+)(?:_|[a-z])',name)
    k = int(rnd[1]) if rnd else None
    context = 'UNKNOWN'
    if k and name=='prosmotry_c'+str(k)+'_S'+match[1]+'.csv':
        context = 'CENTRES' if k in centres else CONTEXT.get(k,'UNKNOWN')
    out = {'strategy':'S'+match[1],'round':k,'context':context,'status':'OK','ranges':[]}
    ref = index['csv'][name]
    if ref is None:
        out['status'] = 'UNREADABLE' if name in index['unreadable'] else 'HEADER'
        return out
    bad,nonempty = [],0
    ranges = out['ranges']
    for pos,cells in records(payload,LOG_HEADER):
        tag = 'BLANK' if not cells else 'ROW' if len(cells)==8 else 'BAD'
        nonempty += bool(cells)
        if tag=='BAD':
            bad.append([pos,len(cells)])
        if ranges and ranges[-1][-1]==tag:
            ranges[-1][1] = pos
        else:
            ranges.append([pos,pos,tag])
    check(nonempty==ref[1] and bad==index['malformed'].get(name,[]),'log_counts')
    return out
