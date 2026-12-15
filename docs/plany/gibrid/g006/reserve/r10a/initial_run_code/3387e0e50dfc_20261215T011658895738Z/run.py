"""Early-only gate and immutable R10A run directories."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,json,traceback
import inputs,pipeline,report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-only',action='store_true');parser.add_argument('--synthetic-record',type=Path,required=True);args=parser.parse_args()
    if not args.early_only:raise PermissionError('Only registered early prefixes are permitted')
    record=json.loads(args.synthetic_record.read_text());assert record['passed'] and record['real_tables_opened']==False
    current={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).resolve().parent.glob('*.py')}
    assert current==record['source_hashes'],'Code changed since synthetic gate'
    _,card=inputs.passports();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run=card[:12]+'_'+stamp
    small=Path(__file__).resolve().parent/'out'/run;large=inputs.PROJECT/'data/regen/gl3v_gibrid/r10a'/run
    small.mkdir(parents=True,exist_ok=False);large.mkdir(parents=True,exist_ok=False)
    try:
        result=pipeline.execute(small,large);result.update(run=run,synthetic_record=str(args.synthetic_record),code_sha256=current,large_path=str(large),small_path=str(small),independent_check='pending')
        (small/'RUN.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        report.write(small,result)
        manifest=[]
        for storage,folder in [('git',small),('ignored',large)]:
            for p in sorted(folder.glob('*')):
                if p.is_file():manifest.append(dict(relative_path=str(p.relative_to(inputs.PROJECT)),storage=storage,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        pipeline.write_csv(pipeline.pd.DataFrame(manifest),small/'manifest.csv');print('READY',small,'LARGE',large,flush=True)
    except BaseException:
        (small/'FAIL.txt').write_text(traceback.format_exc());raise
