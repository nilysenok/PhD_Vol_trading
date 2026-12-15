"""Registered R1: auxiliary fields only, using the immutable first forecast."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,shutil,traceback
import numpy as np
import pandas as pd
import inputs,pipeline,report


def main(source,record_path):
    source=source.resolve()
    record=json.loads(record_path.read_text());assert record['passed'] and not record['real_tables_opened']
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    assert code==record['source_hashes'];inputs.passports()
    run=json.loads((source/'RUN.json').read_text());old_manifest=pd.read_csv(source/'manifest.csv')
    for r in old_manifest.itertuples():assert hashlib.sha256((inputs.PROJECT/r.relative_path).read_bytes()).hexdigest()==r.sha256
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');dest=source.parent/(run['run']+'_R1_'+stamp);dest.mkdir(exist_ok=False)
    try:
        f=pd.read_parquet(Path(run['large_path'])/'forecast.parquet');assert f.t.max()<=pd.Timestamp('2018-12-31')
        old=pd.read_csv(source/'R10A_EARLY_LEDGER.csv',float_precision='round_trip')
        records=[]
        for (branch,block,h),group in f.groupby(['branch','block','h'],sort=True):records.extend(pipeline.ledger_for_block(group.reset_index(drop=True),int(branch),str(block),int(h)))
        new=pd.DataFrame(records);keys=['branch','block','h','kind','rule','ticker','month']
        def normalize(table):
            table=table.copy()
            for k in ['block','kind','rule','ticker','month','source_loss_keys','precise_m17','precise_day','precise_within']:
                table[k]=table[k].fillna('').astype(str)
            return table.sort_values(keys).reset_index(drop=True)
        a,b=normalize(old),normalize(new)
        pd.testing.assert_frame_equal(a.drop(columns=['day','within','sign_within']),b.drop(columns=['day','within','sign_within']),check_exact=True,check_dtype=False)
        diffs=[]
        for field in ['day','within','sign_within']:
            mask=~((a[field]==b[field])|(a[field].isna()&b[field].isna()))
            for i in np.flatnonzero(mask):diffs.append(dict(**a.loc[i,keys].to_dict(),field=field,old=a.loc[i,field],new=b.loc[i,field]))
        decision,hyp=pipeline.decide(new)
        pd.testing.assert_frame_equal(pd.read_csv(source/'decision.csv'),decision,check_exact=True)
        pd.testing.assert_frame_equal(pd.read_csv(source/'hypothesis.csv'),hyp,check_exact=True)
        paper=new.kind.eq('ticker');assert new.loc[paper,'within'].fillna(0).eq(0).all() and new.loc[paper,'sign_within'].eq(0).all()
        for name in ['input_SHA.csv','ROSTER.csv','params.csv','support.csv','first_available.csv']:shutil.copyfile(source/name,dest/name)
        pipeline.write_csv(new,dest/'R10A_EARLY_LEDGER.csv');pipeline.write_csv(decision,dest/'decision.csv');pipeline.write_csv(hyp,dest/'hypothesis.csv');pipeline.write_csv(pd.DataFrame(diffs),dest/'CORRECTION_DIFF.csv')
        result=dict(run,run=dest.name,small_path=str(dest),source_run=str(source),correction='R1 singleton within=0',added_attempts=0,source_code_sha256=run['code_sha256'],code_sha256=code,synthetic_record=str(record_path))
        (dest/'RUN.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');report.write(dest,result)
        (dest/'R1_CHECK.txt').write_text(f'PASS\nsource_manifest_all_SHA=PASS\nforecast_unchanged_SHA=PASS\nall_M17_exact_unchanged=PASS\nall_decisions_exact_unchanged=PASS\ncorrected_cells={len(diffs)}\nnew_attempts=0\nfull_openings=0\ntest2019_openings=0\n')
        manifest=[]
        for p in sorted(dest.iterdir()):
            if p.is_file():manifest.append(dict(relative_path=str(p.relative_to(inputs.PROJECT)),storage='git',bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        manifest.extend(old_manifest[old_manifest.storage.eq('ignored')].to_dict('records'));pipeline.write_csv(pd.DataFrame(manifest),dest/'manifest.csv')
        print('R1_READY',dest,flush=True)
    except BaseException:
        (dest/'FAIL.txt').write_text(traceback.format_exc());raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--synthetic-record',type=Path,required=True);args=parser.parse_args();main(args.source,args.synthetic_record)
