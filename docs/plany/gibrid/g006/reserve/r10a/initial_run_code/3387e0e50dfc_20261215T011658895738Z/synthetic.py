"""Never overwrites test logs; no real parquet reads."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,unittest,traceback
import inputs
import test_model

if __name__=='__main__':
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');folder=Path(__file__).resolve().parent/'tests';folder.mkdir(exist_ok=True)
    log=folder/f'{stamp}.txt'
    with log.open('x') as out:
        result=unittest.TextTestRunner(stream=out,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_model))
        metadata_error=''
        if result.wasSuccessful():
            try:
                refs,card=inputs.passports();out.write(f'PASS metadata-only passports 34+2; card SHA={card}\n')
            except Exception:
                metadata_error=traceback.format_exc();out.write(metadata_error)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).resolve().parent.glob('*.py')}
    record=dict(passed=result.wasSuccessful() and not metadata_error,tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),source_hashes=hashes,log=str(log),real_tables_opened=False,metadata_error=metadata_error)
    target=folder/f'{stamp}.json';target.write_text(json.dumps(record,indent=2)+'\n')
    print(log.read_text());print('SYNTHETIC_RECORD',target)
    raise SystemExit(0 if record['passed'] else 1)
