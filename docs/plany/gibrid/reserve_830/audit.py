"""Document-only admission audit; never loads forecast panels."""
from pathlib import Path
import csv
import hashlib
import io
import subprocess
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
FILES=['g006/reserve/R0_FINDINGS.md','g006/reserve/inventory.csv',
       'g006/reserve/R10_FINDINGS.md','g006/reserve/R14_FINDINGS.md',
       'g006/reserve/R17.md','g006/reserve/R19_DOCUMENTS.md',
       'g006/reserve/R22.md','g006/reserve/R22_S.md',
       'g006/knowledge/RESERVE812_CHECK.md','g006/knowledge/MECHANISMS.csv',
       'kartochki/K722_krug719.md','kartochki/K779_krug776.md']

def historical_bytes():
    """Use the recorded source version; evolving working files are irrelevant."""
    location=Path(__file__).resolve().parent
    pin=json.loads((location/'historical_source.json').read_text())
    assert hashlib.sha256((location/'audit.json').read_bytes()).hexdigest()==pin['audit_sha256']
    assert len(pin['commit'])==40 and all(c in '0123456789abcdef' for c in pin['commit'])
    repo=ROOT.parents[2]
    return {p:subprocess.check_output(['git','show',
                f"{pin['commit']}:docs/plany/gibrid/{p}"],cwd=repo) for p in FILES}


def audit():
    blobs=historical_bytes()
    hashes={p:hashlib.sha256(body).hexdigest() for p,body in blobs.items()}
    rows=list(csv.DictReader(io.StringIO(blobs['g006/reserve/inventory.csv'].decode())))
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
        print('PASS: historical git source verified; 1053 document admissions closed; original hashes unchanged; no panels read')
    else:
        # Preserve the original audit artifact even on an accidental bare invocation.
        print(json.dumps(result,ensure_ascii=False,indent=2))
