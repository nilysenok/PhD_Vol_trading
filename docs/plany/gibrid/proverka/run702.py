from pre702 import *
def main():
 assert (D/'AUDIT702_0.txt').read_text().endswith('PASS\n')
 assert subprocess.run(['shasum','-a','256','-c','PREFREEZE702.txt'],cwd=D).returncode==0
 p=load(D/'params702.csv').set_index(['branch','block','h','ticker'],verify_integrity=True).sort_index()
 dirs=load(D/'directions702.csv').set_index(['branch','block','h','channel','k','ticker'],verify_integrity=True).sort_index()
 scores=[];comps=[];decisions=[]
 for tag,ax,days,good,v,F,T in list(restore()):
  br,block=tag.values()
  if block=='2015Q1':continue
  r=outcomes(ax,v,F[good]);z=inputs(F[good],T[good])[...,2]
  for j,h in enumerate(H):
   rows=p.loc[(br,block,h),:].loc[list(NAMES)]
   center=rows.center.values
   A=rows[[f'm{k}' for k in range(17)]].values
   for ch in 'SVA':
    key=dict(**tag,h=h,channel=ch)
    U=dirs.loc[(br,block,h,ch),:].u.unstack().loc[range(17),list(NAMES)].values
    ell=tangents(z[:,:,j]-center,U)
    score,comp=evaluate(ell,r[:,:,j],mnorm(U,A))
    comps.append(dict(**key,**comp))
    scores.extend(dict(**key,**it) for it in score)
 frame=pd.DataFrame(comps)
 for (br,h,ch),group in frame.groupby(['branch','h','channel']):
  q=group.block.str.contains('Q')
  wins=group.loc[q,'good'].sum();outer=int(group.loc[~q,'good'].item())
  need=3 if br=='full' else 9
  assert q.sum()==(3 if br=='full' else 11)
  decisions.append(dict(branch=br,h=h,channel=ch,wins=wins,outer=outer,passed=int(outer and wins>=need)))
 assert (len(scores),len(comps),len(decisions))==(2448,144,18)
 for name,rows in zip(('score','comparison','decision'),(scores,comps,decisions)):
  f=pd.DataFrame(rows)
  if name!='decision':
   a,b=[f[(f.branch==br)&f.block.str.startswith('2015')].drop(columns='branch').reset_index(drop=True) for br in ['full','T2019']]
   pd.testing.assert_frame_equal(a,b,check_exact=True)
  write(name,rows)
 print(pd.DataFrame(decisions).to_string(index=False));print('PASS')
if __name__=='__main__':main()
