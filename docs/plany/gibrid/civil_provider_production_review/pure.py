"""Independent production calendar/schedule/barrier fixtures; no market/model imports."""
from datetime import date,datetime,time,timedelta,timezone
from pathlib import Path
from hashlib import sha256
import ast,json
from ..civil_provider_production.calendar import calendar,schedule,native_origin_known,MOSCOW
HERE=Path(__file__).resolve().parent

def expected(branch):
    warm,validation,end=(2015,2016,2025) if branch=='full' else (2017,2018,2019)
    q=[(date(y,3*(n-1)+1,1),f'{y}Q{n}','teacher') for y in range(2015,warm+1) for n in range(1,5)]
    return tuple(q+[(date(validation,1,1),str(validation),'validation')]+[(date(y,1,1),str(y),'outer') for y in range(validation+1,end+1)])

def check():
    names=tuple('ARTIFICIAL_'+str(i) for i in range(17));digest=sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()
    counts={}
    for branch in ('full','T2019'):
        rows=list(calendar(branch,names,digest));counts[branch]=len(rows);assert schedule(branch)==expected(branch)
        days=(date(2025 if branch=='full' else 2019,12,31)-date(2015,1,1)).days+1
        assert len(rows)==days*51 and len(set(rows))==len(rows)
        assert all(r[1].hour==9 and r[1].minute==0 and r[1].utcoffset()==timedelta(hours=3) for r in rows)
        assert {r[3] for r in rows}=={1,5,22} and tuple(r[2] for r in rows[:51:3])==names
    try:list(calendar('full',names,'0'*64))
    except ValueError:pass
    else:raise AssertionError('universe drift accepted')
    cut=datetime(2017,1,1,0,tzinfo=MOSCOW);issue=datetime(2017,1,1,9,tzinfo=MOSCOW);previous=date(2016,12,31)
    before=datetime.combine(previous,time.max,MOSCOW);overnight=cut+timedelta(hours=2)
    # DATED policy must explicitly assume before00, not merely before09.
    receipts={(previous,names[0]):(before,'a'*64),(previous,names[1]):(overnight,'b'*64),(previous,names[2]):(cut,'c'*64)}
    assert native_origin_known(previous,names[0],cut,receipts)
    assert not native_origin_known(previous,names[1],cut,receipts)
    assert native_origin_known(previous,names[1],issue,receipts)
    assert not native_origin_known(previous,names[2],cut,receipts)
    assert not native_origin_known(previous,names[3],cut,receipts)
    assert cut.astimezone(timezone.utc)==datetime(2016,12,31,21,tzinfo=timezone.utc)
    assert issue.astimezone(timezone.utc)==datetime(2017,1,1,6,tzinfo=timezone.utc)
    # Sealed old schedule source-code only: derive its fixed constants without import.
    repo=HERE.parents[3];tree=ast.parse((repo/'models_v2/gl3v/gibrid/own_lj_prod_driver.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='schedule')
    assert '2015, 2016, 2025' in ast.unparse(fn) and '2017, 2018, 2019' in ast.unparse(fn)
    out=dict(passed=True,pure_only=True,counts=counts,annual809d9_consistent=True,midnight_vs09_distinct=True,strict_cut_equality=True,UNKNOWN_not_ABSENT=True,registered_universe_drift_denied=True,source_model_admission=False,final_admission=False,historical_values_read=0)
    base=HERE.parent/'civil_provider_production'
    out.update(verdict='CONDITIONAL_CONTRACT_ACCEPT_CODE_PREPARATION',source_sha256={n:sha256((base/n).read_bytes()).hexdigest() for n in ('CONTRACT_DRAFT.md','calendar.py','pure.py')},historical_machine_ingestion_required_for_DATED_scope=False,dated_before_midnight_assumption_must_be_explicit=True,actual_read_allowed=False)
    (HERE/'validation.json').write_text(json.dumps(out,indent=2)+'\n')
    print('PASS independent production calendar/annual/00-vs09/positive-origin metadata checks')

if __name__=='__main__':check()
