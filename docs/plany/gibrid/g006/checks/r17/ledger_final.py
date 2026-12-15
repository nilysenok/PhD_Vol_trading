from compare_ledger import audit
from compare_util import issues,format_notes
from storage import HERE,write
result=audit()
write(HERE/'LEDGER_ISSUES_FINAL.jsonl.gz',issues)
write(HERE/'LEDGER_RESULT_FINAL.jsonl.gz',[result])
write(HERE/'LEDGER_FORMAT_NOTES_FINAL.jsonl.gz',format_notes)
print(result)
if issues:raise AssertionError('ledger differences '+str(len(issues)))
