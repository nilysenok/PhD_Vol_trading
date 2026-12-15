"""Resume ledger comparison after preserved format-only stops."""
import gzip, traceback
from compare import compare_ledger
from storage import HERE
with gzip.open(HERE/'COMPARE_PRIMARY_LEDGER2.txt.gz','xt') as log:
    try:
        result=compare_ledger(HERE/'own_lazy')
        log.write(str(result)+'\n')
        print(result)
    except Exception:
        text=traceback.format_exc()
        log.write(text)
        print(text)
        raise
