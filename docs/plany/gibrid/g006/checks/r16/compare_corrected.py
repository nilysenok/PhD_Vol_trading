"""Corrected registered fields after a preserved primary comparison stop."""
import json
from storage import HERE, load_rows, dump_rows
from compare import AUTHOR, compare_ledger, compare_statuses
from compare_aux import compare_aux
from compare_correction import audit


def main():
    out=HERE/'own_lazy'
    assert (out/'LOCK.json').exists() and (out/'SCORED.json').exists()
    prediction=list(load_rows(HERE/'PREDICTION_COMPARE_INITIAL.jsonl.gz'))
    assert len(prediction)==1 and prediction[0]['predictions']==384750
    result=dict(prediction[0])
    result.update(compare_ledger(out,'R16_EARLY_LEDGER_R1',AUTHOR.parent/'out_fast'))
    result.update(compare_statuses(out))
    result.update(compare_aux(out))
    result.update(audit(out))
    dump_rows(HERE/'COMPARE_CORRECTED_INITIAL.jsonl.gz',[result])
    print(json.dumps(result,sort_keys=True),flush=True)


if __name__=='__main__':
    main()
