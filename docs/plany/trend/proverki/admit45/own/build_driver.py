"""Prepare adaptable independent45 admission driver; source only."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
s=(Path('/tmp/trend44_admit')/'proverka44.py').read_text()
s=s.replace('import saved44 as A','import saved45 as A').replace('from own44_core import TICKERS,positions,reconstruct,key_of','from own45_core import TICKERS,positions as own_positions,reconstruct,key_of').replace('from own44_metrics','from own45_metrics')
s=s.replace('HERE=Path(__file__).resolve().parent;ROOT=A.ROOT;READS=[]','''HERE=Path(__file__).resolve().parent;ROOT=A.ROOT;READS=[]
CURRENT_SPEC=None


def positions(mk):
    if CURRENT_SPEC is None:raise ValueError('independent candidate spec unset')
    return own_positions(mk,CURRENT_SPEC)


def spec_for(selected):
    family,x,y=selected['family'],selected['x'],selected['y']
    if family=='G45A':return (x,y/100,None,None,.50,3)
    if family=='G45B':return (63,.75,None,None,x/100,y)
    if family=='G45C':return (63,.75,x,y/100,.50,3)
    raise ValueError('unknown independently enumerated family')''')
s=s.replace("abs(z.scale.to_numpy()-17/3)","abs(z.scale.to_numpy()-result['scale'])")
a=s.index('    audit=A.audit(rate);selected=');z=s.index('\n\n\nif __name__',a)
s=s[:a]+'''    audit=A.audit(rate)
    results=[]
    global CURRENT_SPEC
    for family,selected in audit['selected'].items():
        CURRENT_SPEC=spec_for(selected)
        pos,unit_diagnostics=positions(mk);own=reconstruct(mk,pos)
        own['scale']=17/CURRENT_SPEC[-1]
        candidate=selected['name']
        diff=compare(own,A.read(candidate))
        values={k:metrics(own,rate,k) for k in ('full','h1','h2')};nextval=metrics(own,rate,'full','next')
        for key in values:
            for field in ('sharpe','orig17','active','dd','ret252'):
                if abs(values[key][field]-selected['metrics'][key][field])>1e-8:raise ValueError('independent aggregate mismatch '+key+' '+field)
        if nextval['sharpe']!=selected['next_metrics']['sharpe']:raise ValueError('own next Sharpe mismatch')
        if min(v['sharpe'] for v in values.values())<.92 or values['full']['orig17']<audit['control_orig17'] or values['full']['calendar_income_legacy']<14.8:raise ValueError('own development admission failed')
        causal=causal_check(mk,own)
        results.append({'candidate':candidate,'family':family,'max_diff':diff,'metrics':values,'next_metrics':nextval,
            'yearly':yearly(own,rate),'leverage_max':own['leverage_max'],'future_mutations':causal,'unit_diagnostics':unit_diagnostics})
    if fingerprint(mk)!=rawfp:raise ValueError('own raw input mutated')
    after=pinned()
    if before!=after:raise ValueError('pin metadata changed')
    result={'verdict':'ADMIT DEVELOPMENT ONLY' if results else 'NO ELIGIBLE DISTINCT CANDIDATE',
            'gate_authorized':False,'saved24':audit,'own_candidates':results,'cash_book_proof':book_proof,'reads':READS,
            'historical_cap':123,'current_gate_preservation':124,
            'limits':'Only independently selected family candidates simulated; other saved24 aggregates checked. No2022market/gate series. Conditional old-unit contract; no source correction certification.'}
    _write_result(output,result)
    print(json.dumps({'verdict':result['verdict'],'candidates':[r['candidate'] for r in results]},indent=2),flush=True)
'''+s[z:]
s=s.replace('--development44','--development45').replace('args.development44','args.development45')
(HERE/'proverka45.py').write_text(s)
print('driver source prepared, not imported')
