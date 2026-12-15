"""Bind published RESULT claims to already independently verified aggregates only."""
from fractions import Fraction as Q
from source import HERE,G006
from evaluate_run import load
from compare_forecasts import author
from storage import write

report=(G006/'reserve/r17/RESULT.md').read_text()
rows=list(load(HERE/'own_eval_balanced/ledger.jsonl.gz'))
own={(r['branch'],r['block'],r['kind'],r['rule']):r['values']for r in rows if r['ticker']=='ALL'}
verified=[]
for branch,year in [('E2016','2016'),('E2018','2018')]:
    for base in ('S0','SE'):
        v=own[branch,year,'contrast','S1/'+base]
        text=format(v['m17']['value'],'.10f').replace('-','−')
        assert text in report
        assert v['J']['sign']<0 and v['within']['sign']<0
        verified.append(dict(branch=branch,base=base,D=text,J_negative=True,within_negative=True))
means={r['rule']:r['values']for r in rows if r['branch']=='E2018'and r['block']=='2018'and r['kind']=='mean_diag'}
for base in ('mu0','muE'):
    for field in ('MSE_Y','MSE_D'):assert Q(means['mu1'][field])<Q(means[base][field])
states=list(load(HERE/'own_eval_balanced/decision.jsonl.gz'))
assert sum(r['status']=='unavailable'for r in states)==2
assert sum(r['status']=='fail'for r in states)==16
assert not any(r['status']=='pass'for r in states)
for r in load(HERE/'own_eval_balanced/verdict.jsonl.gz'):assert r['status']=='fail'
for r in author('decision'):
    if r['block']in ('2016','2018'):assert int(r['common_winners'])=={'2016':5,'2018':2}[r['block']]
notes=[r for r in load(HERE/'SUPPLEMENTARY_TEXT_CONTAINMENT.jsonl.gz')if r['file']=='R17_EARLY_LEDGER.csv.gz']
assert len(notes)==188
maximum=max(max(Q(r['lo'])-Q(r['value']),Q(r['value'])-Q(r['hi']),Q(0))for r in notes)
assert maximum==Q(1,10**79)
summary=dict(external_claims=verified,MSE_Y_and_D_2018_improved_to_both=True,
    internal_passes=[0,0],unavailable=2,fail=16,common_winners=[5,2],
    ledger_print_containment_notes=188,max_print_exit=str(maximum),
    literal_technical_selftest_4284_and_156_not_rerun=True,code_implementation_not_read=True)
write(HERE/'TEXT_AUDIT_RESULT.jsonl.gz',[summary]);print('TEXT_CLAIMS_PASS')
