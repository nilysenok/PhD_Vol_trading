"""Document-only admission audit; never loads forecast panels."""
from pathlib import Path
import csv
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
FILES=['g006/reserve/R0_FINDINGS.md','g006/reserve/inventory.csv',
       'g006/reserve/R10_FINDINGS.md','g006/reserve/R14_FINDINGS.md',
       'g006/reserve/R17.md','g006/reserve/R19_DOCUMENTS.md',
       'g006/reserve/R22.md','g006/reserve/R22_S.md',
       'g006/knowledge/RESERVE812_CHECK.md','g006/knowledge/MECHANISMS.csv',
       'kartochki/K722_krug719.md','kartochki/K779_krug776.md']

def audit():
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in FILES}
    with (ROOT/'g006/reserve/inventory.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==1053
    assert {r['early_oos'] for r in rows}=={'unverified'}
    assert {r['ensemble'] for r in rows}=={'closed'}
    assert {r['status'] for r in rows}=={'research_replay'}
    keys={(r['n'],r['pravilo']) for r in rows};assert len(keys)==1053
    return dict(scope='documents_only_no_panels',rows=len(rows),
                early_oos='unverified',ensemble='closed',status='research_replay',
                admitted_early_selector_rows=0,source_sha256=hashes)

if __name__=='__main__':
    out=Path(__file__).with_name('audit.json');result=audit()
    if '--check' in sys.argv:
        assert json.loads(out.read_text())==result
        print('PASS: 1053 document admissions closed; source hashes verified; no panels read')
    else:
        out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print('WROTE document audit')
