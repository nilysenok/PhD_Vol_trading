"""Only prespecified early inventories and registered initial-full replay."""
from pathlib import Path
import re,hashlib,numpy as np,pandas as pd
import full590 as f
R=f.ROOT;P=R/'proverka';KEY=['branch','block','h','k'];E=P/'early_590_checked'
def run():
 t=pd.read_csv(R/'g006/knowledge/TRANSFER_590.csv',float_precision='round_trip');own=pd.read_csv(E/'transfer.csv',float_precision='round_trip').melt(id_vars=KEY,value_vars=['a5','new5','t5','p5','a22','new22','t22','p22'],var_name='field',value_name='value')
 q=t.set_index(KEY+['field']).sort_index();own=own.set_index(q.index.names).sort_index();pd.testing.assert_index_equal(own.index,q.index);np.testing.assert_allclose(own.value,q.value,rtol=1e-12,atol=1e-14);assert t['round'].eq(590).all() and t.source.eq('early_590/transfer.csv').all() and len(t)==1296 and t.attempts.eq(1).all() and t.openings.eq(0).all() and t.sha256.eq(hashlib.sha256((R/'early_590/transfer.csv').read_bytes()).hexdigest()).all()
 cross=pd.read_csv(R/'g006/knowledge/CROSS_590.csv',float_precision='round_trip');own=pd.read_csv(E/'controls.csv',float_precision='round_trip');own.anchor=own.anchor.str.replace('A','',regex=False).astype(int);diag=own.k.map({5:'I',22:'G',63:'D'});own=own.loc[own.method.ne(diag)].set_index(KEY+['method','anchor']).sort_index();q=cross.set_index(own.index.names).sort_index();pd.testing.assert_index_equal(own.index,q.index);np.testing.assert_allclose(own.loss,q.value,rtol=1e-12,atol=1e-14);assert q['round'].eq(590).all() and q.source.eq('early_590/CONTROLS.csv').all() and len(q)==1944 and q.attempts.eq(1).all() and q.openings.eq(0).all() and q.sha256.eq(hashlib.sha256((R/'early_590/CONTROLS.csv').read_bytes()).hexdigest()).all();print('PASS1296transfer+1944extra controls, exact identifiers/SHA, no openings',flush=True)
 rows=[]
 for line in (R/'g006/knowledge/initial590.sha256').read_text().splitlines():
  sha,name=line.split();assert re.fullmatch(r'H590_(P(5|22|63)|group)_full_h(1|5|22)\.(parquet|json)',name)
  initial=f.s.storage._safe_bytes(f.DATA/'initial590_full'/name);final=f.s.storage._safe_bytes(f.DATA/'krug_590'/name);assert hashlib.sha256(initial).hexdigest()==sha and hashlib.sha256(final).hexdigest()==sha;rows.append(dict(file=name,sha256=sha,identical=True))
 assert len(rows)==12 and {v['file'] for v in rows}=={*[f'H590_P{k}_full_h{h}.parquet' for k in (5,22,63) for h in (1,5,22)],*[f'H590_group_full_h{h}.json' for h in (1,5,22)]};pd.DataFrame(rows).to_csv(P/'INITIAL_ARCHIVE_590.csv',index=False,mode='x');print('PASS12initial full files physically byte-identical to final',flush=True)
 replay=pd.read_csv(R/'g006/knowledge/REPLAY_590.csv',float_precision='round_trip');rez=pd.read_csv(R/'krug_590/REZ.csv',float_precision='round_trip').set_index(['period','h','pravilo'])
 assert len(replay)==18 and replay.attempts.sum()==18 and replay.pair_full.sum()==3 and replay.number_full.sum()==9
 for x in replay.itertuples():assert abs(x.value-rez.loc[(x.period,x.h,x.rule),'m17'])<=1e-14+1e-12*abs(x.value)
 print('PASS initial replay18attempts/3pairs/9numbers; repeated rules explicit',flush=True)
if __name__=='__main__':run()
