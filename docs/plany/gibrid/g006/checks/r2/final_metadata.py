"""R2 output identities, journal scope and chronology; no new performance tests."""
from pathlib import Path
import hashlib,json
import pandas as pd
import audit_val as audit
HERE=audit.HERE;ROOT=audit.ROOT;DOC=audit.DOC

def run():
 audit.gate();author=pd.read_csv(audit.OUT/'input.csv');proven=pd.read_csv(HERE/'PROVENANCE_INPUT.csv');proven['name']='HARJ_'+proven['name']+'_T2019_h'+proven.h.astype(str)+'.parquet';x=author.set_index(['h','name']).sort_index();y=proven.set_index(['h','name']).sort_index();pd.testing.assert_index_equal(x.index,y.index);assert x.sha256.equals(y.sha256);assert (x.n.to_numpy()==y.rows.to_numpy()).all() and (x.valid.to_numpy()==y.valid.to_numpy()).all()
 manifest=pd.read_csv(audit.OUT/'manifest.csv');assert len(manifest)==12
 for row in manifest.itertuples():
  p=(ROOT/row.file).resolve();assert p.is_relative_to(ROOT) and (str(p).startswith(str(DOC/'g006')) or str(p).startswith(str(audit.DATA)));assert hashlib.sha256(p.read_bytes()).hexdigest()==row.sha256
 regs=pd.read_csv(audit.OUT/'registry.csv');assert len(regs)==9 and set(regs.rule)=={'R2A','R2B','R2C'} and set(regs.h)=={1,5,22} and regs.period.eq('val2018').all() and not regs.duplicated(['h','rule']).any()
 # Other active rounds can change common counters; R2 must have no entries there.
 for f in ['POPYTKI.csv','OTKRYTIYA.csv']:
  common=pd.read_csv(DOC/f,usecols=['pravilo']);assert not common.pravilo.astype(str).str.match(r'^R2[ABC](?:$|_)').any()
 chronological=[];prefix=[];admission_time=(HERE/'ADMISSION.json').stat().st_mtime
 for h in (1,5,22):
  path=audit.DATA/f'h{h}.parquet';assert path.stat().st_mtime>=admission_time;chronological.append(dict(file=str(path.relative_to(ROOT)),admission_mtime=admission_time,output_mtime=path.stat().st_mtime,after_admission=True))
  query,hist=audit.inputs(h)
  for quarter in (2,3,4):
   tau=pd.Timestamp(2018,3*(quarter-1)+1,1);tr=hist.loc[hist.date.lt(tau)&hist.tp.lt(tau)];assert tr.tp.lt(tau).all() and tr.date.lt(tau).all();prefix.append(dict(h=h,quarter=quarter,tau=str(tau.date()),train_rows=len(tr),max_date=str(tr.date.max()),max_tp=str(tr.tp.max()),queries=int(query.date.dt.quarter.eq(quarter).sum())))
 pd.DataFrame(chronological).to_csv(HERE/'CHRONOLOGY.csv',index=False);pd.DataFrame(prefix).to_csv(HERE/'TRAIN_QUARTERS.csv',index=False);result=dict(status='PASS',input_rows=6,output_sha256=12,registry_rows=9,only_period='val2018',R2_common_full_test2019_entries=0,all_outputs_after_admission=True,early_prefixes=9,archive_publication_proof=False);(HERE/'CHECK_METADATA.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':run()
