from run720 import *
import gzip
def verify():
 subprocess.run(['shasum','-a','256','-c','FREEZE720.txt'],cwd=D,check=True)
 keys=['branch','block','h']
 ledger=pd.read_csv(P/'early_618/ledger.csv',usecols=keys+['rule','days','sha256'],dtype={'block':str})
 own=load(D/'archive720.csv')
 x=ledger[ledger.rule=='XP'].merge(own,on=keys+['days'],validate='one_to_one')
 assert len(x)==54
 print('XP differing SHA',sum(x.sha256_x!=x.sha256_y))
 return ledger
if __name__=='__main__':verify()
