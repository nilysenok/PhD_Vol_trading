"""One fetch for two metadata parsers. Never stores original PDFs."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import S13_headers

def main():
    checker=Path('../checks/s13/parser.py')
    assert checker.is_file()
    with Path('S13_inventory.csv').open() as f:
        hashes={r['slot']: r['sha'] for r in csv.DictReader(f) if r['sha']}
    with Path('S13_independent.jsonl').open('x') as out:
        def audit(slot,data):
            result=subprocess.run([sys.executable,'-B',str(checker),'--sha',hashes[slot],'--slot',slot],
                                  input=data,stdout=subprocess.PIPE,check=False)
            if result.returncode:
                out.write(json.dumps(dict(slot=slot,exit=result.returncode))+"\n")
                out.flush()
                return
            out.write(json.dumps(json.loads(result.stdout),ensure_ascii=False)+'\n')
            out.flush()
        S13_headers.main(audit)

if __name__=='__main__':
    main()
