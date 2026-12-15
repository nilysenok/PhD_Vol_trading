from pre684 import *
def enforce(file):
 subprocess.run(['shasum','-a','256','-c',file],cwd=D,check=True)
if __name__=='__main__':
 enforce('SYNTH684.txt');enforce('PREFREEZE684.txt')
 assert 'PASS 54 cuts, 918 rows' in (D/'PRE684_0.txt').read_text()
 rows=[];stats=[];orig=[]
 for meta,data,x,z,cache,info in graphs():
  orig.append(info.copy())
  records=list(summary(meta,x,z,cache,info))
  assert len(records)==51
  rows.extend(records);stats.append(info)
 assert pd.DataFrame(orig).to_csv(index=False)==(D/'cuts684.csv').read_text()
 assert pd.DataFrame(INPUT).to_csv(index=False)==(D/'source684.csv').read_text()
 assert len(rows)==2754
 for n,a in [('sensitivity',rows),('checks',stats)]:pd.DataFrame(a).to_csv(D/(n+'684.csv'),index=False,mode='x')
 t=pd.DataFrame(stats);print(t.den.min());print(t.iloc[:,9:].max())
 print('PASS',len(rows))
