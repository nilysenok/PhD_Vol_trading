"""Check every displayed quantitative claim against verified published tables."""
from pathlib import Path
import sys
import re
import json
from decimal import Decimal
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).parent))
import summary150_191 as summary
DOC=summary.DOC


def number(word):return word.replace(',','.').replace('−','-').replace('–','-')


def rounded(word,actual):
    value=Decimal(number(word));tolerance=float(Decimal(10)**value.as_tuple().exponent)/2
    assert abs(float(value)-actual)<=tolerance+abs(actual)*1e-14,(word,actual,tolerance)


def audit():
    summary.audit();text=(DOC/'ADAPTACIYA_150_191.md').read_text();checks=0
    counts=json.loads((DOC/'proverka/CHECK_SUMMARY150_191.json').read_text())
    assert counts['formulas']==126 and counts['gate_counts_independent']=={'plan0':71,'plan1':126,'plan2':0,'plan3':0}
    assert counts['goal_count_exact']['3']==114 and counts['all_exact_three_are_full']
    assert all(r['goals_T2019']==0 for r in counts['exact_three_cases'])
    assert 'Из 126 формул 71' in text and 'все 126' in text and 'выполнили 114' in text
    assert counts['plan0_display_precision_count']==73
    assert {r['rule'] for r in counts['plan0_rounding_changed_cases']}=={'H158_P22','H181_P5'}
    assert 'H158_P22 и H181_P5' in text;rounded('0,396869753',counts['component_reference_inputs'][-1]['m17'])
    rez=pd.read_csv(DOC/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
    for match in re.finditer(r'^H(150|151|152)_P22\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)$',text,re.M):
        n=int(match[1]);r=pd.read_csv(DOC/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo'])
        for h,word in zip((1,5,22),match.groups()[1:]):rounded(word,r.loc[('T2019',h,f'H{n}_P22'),'m17']);checks+=1
    target={1:.292,5:.469,22:.678};periodmap={'2017–25':'full','2019':'T2019','03.02':'extended'}
    for match in re.finditer(r'^(2017–25|2019|03\.02)\s+(1|5|22)\s+([\d,]+)\s+([\d,]+)\s+([+−][\d,]+)\s+(да|нет)$',text,re.M):
        period=periodmap[match[1]];h=int(match[2]);actual=float(rez.loc[(period,h,'H152_P22'),'m17']);goal=target[h] if period!='T2019' else {1:.207,5:.293,22:.310}[h]
        rounded(match[3],goal);rounded(match[4],actual);rounded(match[5],actual-goal);assert match[6]==('да' if actual<=goal else 'нет');checks+=3
    assert checks==36,checks
    words=re.search(r'Без 2022 получено ([\d,]+) / ([\d,]+) / ([\d,]+)',text).groups()
    for h,word in zip((1,5,22),words):rounded(word,rez.loc[('full_bez2022',h,'H152_P22'),'m17']);checks+=1
    dm=pd.read_csv(DOC/'krug_152/DM_BENCHMARKS.csv').set_index(['period','h','pravilo','benchmark'])
    primary=pd.read_csv(DOC/'krug_152/ZNACH.csv').set_index(['period','h','pravilo'])
    for match in re.finditer(r'^\s*(1|5|22)\s+([\de,−]+)\s+([\de,−]+)\s+([\de,−]+)\s+([\de,−]+)\s+([\de,−]+)$',text,re.M):
        h=int(match[1]);full=dm.loc[('full',h,'H152_P22','harj')]
        values=[full.p2,full.p2_holm3_harj,full.p2_holm9,dm.loc[('full_bez2022',h,'H152_P22','harj'),'p2'],primary.loc[('extended',h,'H152_P22'),'p2']]
        for word,value in zip(match.groups()[1:],values):rounded(word,value);checks+=1
    assert checks==54,checks
    attempts=pd.read_csv(DOC/'POPYTKI.csv');opens=pd.read_csv(DOC/'OTKRYTIYA.csv')
    attempts=attempts.loc[pd.to_numeric(attempts.krug.astype(str).str.extract(r'^(\d+)')[0]).le(191)]
    opens=opens.loc[pd.to_numeric(opens.krug.astype(str).str.extract(r'^(\d+)')[0]).le(191)]
    assert len(attempts)==9585,len(attempts)
    last=opens.iloc[-1];assert last[['nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019']].tolist()==[902,841,2672,2490],last
    assert '9585 попыток, 902/841' in text and '2672/2490' in text
    print(json.dumps(dict(status='PASS',displayed_metric_values=checks,formulas=126,plan0=71,plan1=126,plan2=0,plan3=0,all_full_targets=114,attempts=9585,registry_counts=[902,841,2672,2490]),ensure_ascii=False))


if __name__=='__main__':audit()
