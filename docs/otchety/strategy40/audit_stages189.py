"""Descriptive screen on three sealed S3 series, independent of any promotion."""
from itertools import product
import json
from math import fsum
from statistics import median

from audit_trend import HERE, need, signed, source_folder

PINS = {
 'trend189_01':'b4e6402546d345289b94535718bcf979039f52986a85a5beaab1f76169668aab',
 'resample189_01':'8f7abba921ce37af1d492bad6cbded7b2d917b094c28dd6a7e8eb35a019d6426',
 'development_16':'9a8b10512be990f319320c8f313bc6dcf4004b81b70d56ef3855e1c770931de8'}
SCREENS = [('K0', ['main']),('K0 K1', ['main']),('K0 K1', ['adjusted']),
           ('K0 K1', ['entry','exit','both']),('K0 K1', ['main_double_fee','both_double_fee'])]


def receipts(name):
    rows = list(map(json.loads,signed(HERE/(name+'.jsonl'),PINS[name]).splitlines()))
    need(rows[0]['event']=='START' and rows[-1]['event']=='PASS','receipt status')
    return rows[1:-1]


def stages(series,index):
    current = [key for key,flags in series.items() if all(flags)]
    counts = [len(current)]
    for references,fields in SCREENS:
        def passes(key):
            return all(index[key,ref][part][k] is not None and index[key,ref][part][k]>0
                       for ref,part,k in product(references.split(),('h1','h2'),fields))
        current = [key for key in current if passes(key)]
        counts.append(len(current))
    return counts,current


def months(keys,comparisons):
    """Keep earlier decisions fixed and subtract one recorded month from each part."""
    pins = {r['number']:r['pin'] for r in receipts('resample189_01')}
    kept = []
    for label,first,n in [('h1',2015,48),('h2',2019,36)]:
        grid = {}
        for key in keys:
            i = int(key[:-1])
            data = json.loads(signed(source_folder(i)/f'out{i}.json',pins[i]))
            part = data['candidates'][key[-1]]['controls']['K0']['coverage'][label]
            row = part['series']
            need(len(row)==n and abs(fsum(row)-comparisons[key,'K0'][label]['main'])<1e-10,
                 'month totals')
            grid[key] = row
        top = max(range(n),key=lambda j:median(row[j] for row in grid.values()))
        gains = [row[top] for row in grid.values()]
        outcomes = [{k for k,row in grid.items() if fsum(row[:j]+row[j+1:])>0} for j in range(n)]
        print('Month',first+top//12,1+top%12,min(gains),median(gains),max(gains),
              'positive without',len(outcomes[top]),'worst remaining',min(map(len,outcomes)))
        kept.append(outcomes[top])
    return sorted(set.intersection(*kept))


def run():
    journal = receipts('trend189_01')
    corrections = {r['original']:r for r in journal if r['event'] in ('CLOCK','PAYOUT')}
    comparisons = {(r['key'],r['control']):r for r in journal if r['event']=='CONTROL'}
    checks = {r['key']:r for r in journal if r['event']=='VERIFIED'}
    need(len(checks)==380 and len(corrections)==20 and
         set(comparisons)==set(product(checks,['K0','K1'])),'audit history')
    observed = set()
    for block in receipts('development_16'):
        if block['strategy']!='S3':
            continue
        i = block['series']
        flags = {}
        for r in block['rows']:
            key = r['id']
            if key in corrections:
                v = corrections[key]
                need(r['hits']==v['prior'],'prior threshold flags')
                flags[v['key']] = v['current']
            else:
                flags[key] = r['hits']
        need(len(flags)==120 and not observed.intersection(flags),'series keys')
        observed.update(flags)
        counts,remaining = stages(flags,comparisons)
        print(i,counts)
        if i!=3:
            continue
        failures = {q['id']:set(q['fails']) for q in block['rows']}
        omit = [k for k in remaining if not failures[k].intersection({'K0_omit_year','K0_omit_ticker'})]
        distinct = [k for k in omit if not checks[k]['duplicates']]
        need(all((checks[k]['duplicates']>0)==('U6' in failures[k]) for k in flags),'U6')
        samples = {str(r['number'])+tag:v for r in receipts('resample189_01')
                   for tag,v in r['values'].items()}
        need(set(samples)==set(flags) and all(v['passed']==('K0_bootstrap' not in failures[k])
                                              for k,v in samples.items()),'sample')
        only = {k for k in flags if all(flags[k]) and samples[k]['coverage']
                and failures[k]=={'K0_bootstrap'}}
        print('Year, stock, similarity',len(omit),len(distinct),distinct)
        print('Only bootstrap',len(only),'outside screen',sorted(only-set(distinct)))
        print('Minimum',min((v['nonpositive'],k) for k,v in samples.items()),
              'passed',sum(v['passed'] for v in samples.values()))
        print('Both parts without the respective peak months',months(distinct,comparisons))
    need(observed==set(checks)-set(corrections),'originals must be replaced exactly once')


if __name__=='__main__':
    run()
