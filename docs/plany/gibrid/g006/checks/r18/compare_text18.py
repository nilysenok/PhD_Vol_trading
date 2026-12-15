"""Every printed table cell and stated numerical contrast, existing aggregates only."""
import re,json,gzip
from collections import Counter
from fractions import Fraction as Q
from compare_tools18 import *
from composition import NAMES

LEDGER={};CHECKS=[]

def row(year,kind,rule,ticker='ALL',estimate='none'):
    return LEDGER['E'+str(year),str(year),kind,rule,ticker,estimate]


def rounded(token,value,where):
    s=token.replace('−','-').replace(',','.').lstrip('+');digits=len(s.partition('.')[2]);u=Q(s)
    if abs(u-Q(value))>Q(1,2*10**digits):problem(where,token,'printed_rounding',value,token)
    CHECKS.append(dict(where=where,token=token,source=str(value)))


def tables(text,filename):
    header=[];year=None
    for number,line in enumerate(text.splitlines(),1):
        if line.startswith('Год2016:'):year=2016
        if line.startswith('Год2018:'):year=2018
        if not line.startswith('|'):continue
        c=[x.strip()for x in line.strip('|').split('|')]
        if c[0]in ('Год','Имя'):header=c;continue
        where=filename+':'+str(number)
        if c[0]in ('2016','2018'):
            y=int(c[0])
            if c[1]in ('S','C'):
                rounded(c[3],row(y,'contrast',c[1]+':'+c[2])['D'],where)
            elif len(c)==5:
                r=row(y,'contrast','S:'+c[1])
                fields=['D','J_cov','within_gain']if header[2]=='D'else['J_cov','within_gain','without_max']
                for token,field in zip(c[2:],fields):rounded(token,r[field],where)
        elif c[0]in NAMES:
            for token,pair in zip(c[1:],('J/R','J/E','J/L')):rounded(token,row(year,'name','S:'+pair,c[0])['mean_gain'],where)


def run():
    admit();author=csvrows('R18_EARLY_LEDGER')
    for r in author:LEDGER[r['branch'],r['block'],r['kind'],r['rule'],r['ticker'],r['estimate']]=r
    texts={name:(AUTHOR.parent/name).read_text()for name in ('RESULT.md','ANALIZ.md')}
    for name,text in texts.items():tables(text,name)
    equal(len(CHECKS),150,'text','all_table_cells')
    claims=[('0,00002098',2016,'contrast','S:J/E','mean_gain_D'),('0,00002097955',2016,'contrast','S:J/E','mean_gain_D')]
    for token,y,kind,rule,field in claims:
        equal(any(token in t for t in texts.values()),True,'text',token);rounded(token,row(y,kind,rule)[field],'prose')
    for y,vals in [(2016,('0,00180458','0,00057513','0,00037288','0,00085253')),(2018,('0,00000790','0,00049626','0,00077420','0,00004011'))]:
        for token,field in zip(vals,('up_gain','up_harm','down_gain','down_harm')):
            equal(token in texts['ANALIZ.md'],True,'prose',token);rounded(token,row(y,'contrast','S:J/R')[field],'prose')
    for y,vals in [(2016,('0,259301','0,268773')),(2018,('0,058482','0,060310'))]:
        for token,pair in zip(vals,('J/R','J/E')):
            equal(token in texts['ANALIZ.md'],True,'prose',token);rounded(token,row(y,'contrast','S:'+pair)['max_date_share'],'prose')
    for y,token in [(2016,'−0,04243681'),(2018,'−0,01487921')]:
        r=row(y,'feature_diag','z_hat/z_bar');equal(token in texts['ANALIZ.md'],True,'prose',token);rounded(token,r['R2'],'R2')
    f=LEDGER['E2016','2015Q2','feature_diag','z_hat/z_bar','ALL','none'];rounded('−6,9411',f['R2'],'first_warm_R2')
    for token,pair,estimate in [('0,00414762','J/R','J'),('0,00417134','J/R','R'),('0,00709358','J/L','J'),('0,00710819','J/L','L')]:
        equal(token in texts['ANALIZ.md'],True,'prose',token);rounded(token,row(2016,'price_diag','S:'+pair,estimate=estimate)['MSE_price'],'MSE_price')
    y_gain=[];d_gain=[]
    for y in (2016,2018):
        for pair in ('J/R','J/E','J/L'):
            r=row(y,'contrast','S:'+pair);y_gain.append(Q(r['mean_gain_Y']));d_gain.append((y,pair,Q(r['mean_gain_D'])))
        for pair in ('J/R','J/E'):equal(Q(row(y,'contrast','S:'+pair)['D'])>0,True,(y,pair),'positive_S')
        equal(Q(row(y,'contrast','S:J/L')['D'])<0,True,y,'negative_JL');equal(Q(row(y,'contrast','C:J/R')['D'])<0,True,y,'negative_CJR')
        equal(Q(row(y,'price_diag','S:J/L',estimate='J')['meanDhat'])>0,True,y,'self_price_positive')
    equal(all(v<0 for v in y_gain),True,'text','six_MSEY_worse')
    equal([(y,p)for y,p,v in d_gain if v>0],[(2016,'J/E')],'text','five_of_six_MSED_worse')
    equal(Q(row(2018,'contrast','C:J/E')['D'])>0 and Q(row(2018,'contrast','C:J/E')['within_gain'])<0,True,'text','CJE2018_signs')
    for y,expected in [(2016,dict(changed_rows=62,up=34,down=28)),(2018,dict(changed_rows=48,up=19,down=29))]:
        for f,v in expected.items():equal(int(row(y,'contrast','S:J/R')[f]),v,y,f)
        date='2016-09-09'if y==2016 else'2018-07-09'
        for pair in ('J/R','J/E'):
            r=row(y,'contrast','S:'+pair);equal(r['max_date'],date,(y,pair),'max_date')
            equal(Q(r['without_max'])<0,y==2016,(y,pair),'delete_sign')
    for y,expected in [(2016,{'MTLR','RTKM','TATN'}),(2018,{'AFLT','MGNT'})]:
        sets=[]
        for pair in ('J/R','J/E','J/L'):
            sets.append({n for n in NAMES if Q(row(y,'name','S:'+pair,n)['mean_gain'])>Q(1,10**10)and row(y,'name','S:'+pair,n)['eligible_changed']=='1'})
        equal(set.intersection(*sets),expected,y,'common_winner_names')
        dominant='MTLR'if y==2016 else'MGNT'
        equal(Q(row(y,'name','S:J/R',dominant)['D'])>Q(row(y,'contrast','S:J/R')['D']),True,y,'dominant_exceeds_total')
    feature=[r for r in author if r['kind']=='feature_diag'and r['reason']!='missing_feature_name']
    equal(all(Q(r['zero_fraction'])==0 for r in feature),True,'text','warm_zero_mass')
    decisions=csvrows('decision');equal(Counter(r['status']for r in decisions),Counter(fail=16,unavailable=2),'text','16_fail2_cold')
    certpoints=sum(v in ('exact','interval')for r in author for k,v in r.items()if k.endswith('_status'))
    equal(certpoints,9666,'text','certificate_points');equal(sum(r['kind']in ('loss','contrast')for r in author),360,'text','registered_identities')
    forecast=csvrows('forecasts');equal(len(forecast),25670,'text','keys');equal(8*len(forecast),205360,'text','actions');equal(4*len(forecast),102680,'text','means')
    equal(len(csvrows('coefficients')),306,'text','coefficients');equal(sum(int(r['attempts'])for r in author),144,'text','attempts');equal(sum(int(r['repeat'])for r in author),36,'text','replay')
    with gzip.open(AUTHOR/'PREPARATION.json.gz','rt')as f:prep=json.load(f)
    equal(len(prep['prefix']),36,'text','prefix_controls');equal(all(r['rows']==17 and r['exact']==1 for r in prep['prefix']),True,'text','prefix_checks_pass')
    with gzip.open(AUTHOR.parent/'R18_B_SYNTHETIC_01.txt.gz','rt')as f:log=f.read()
    equal(bool(re.search(r'Ran 9 tests.*?OK.*?RC 0',log,re.S)),True,'text','author_9_B_tests')
    note('ANALIZ.md','shared_coefficients','Clarify J/E/L share betaJ, R has separately fitted betaR')
    note('RESULT.md','new_action','Prefer new selection rule: menu B/XP stays fixed')
    note('RESULT.md','comparison_permission','Permission now exists; completion remains pending metadata C')
    write(HERE/'TEXT_NUMBER_LINKS_INITIAL.jsonl.gz',CHECKS)
    finish('COMPARE_TEXT',dict(table_cells=150,rounded_claims=len(CHECKS),text_sha256={k:hashlib.sha256(v.encode()).hexdigest()for k,v in texts.items()}))

if __name__=='__main__':run()
