from compare_ledger import audit
from compare_util import issues
from storage import HERE,write
result=audit()
write(HERE/'LEDGER_ISSUES_REPLAY1.jsonl.gz',issues)
write(HERE/'LEDGER_RESULT_REPLAY1.jsonl.gz',[result])
print(result)
if issues:raise AssertionError('ledger differences '+str(len(issues)))
