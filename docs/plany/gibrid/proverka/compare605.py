from base605 import *
def extra():
 cols=['branch','block','h','ticker']
 key=cols[:3]
 inputs=load(D/'inputs605.csv.gz')
 assert inputs.equals(load(D/'inputs603.csv.gz'))
 hist=load(D/'dates605.csv.gz')
 old=load(D/'dates603.csv.gz')
 assert hist[old.columns].equals(old)
 inp=inputs.rename(columns={'Me':'eM','We':'eJtmp','Je':'eJ'}).rename(columns={'eJtmp':'eW'}).drop(columns=['e','u'])
 datekey=['branch','block','ticker','day']
 table('inputs_K606',inp,load(P/'early_603/inputs.csv.gz'),datekey)
 table('inputs',inp,load(A/'inputs.csv.gz'),datekey)
 for name in ['early_603','early_605']:
  table('past_'+name,hist[old.columns].drop(columns='s'),load(P/name/'past.csv.gz'),cols+['v'])
 middle=hist.drop(columns=['z','k'])
 table('middle',middle,load(A/'middle.csv.gz'),cols+['v'])
 p=load(D/'params605.csv')
 p['status']=np.select([p.n<22,(p.nd==0)|(p.nd==p.n),(p.nh==0)|(p.nh==p.n),(p.nx==0)|(p.nx==p.n)],['short','end','mid','x'],'ok')
 assert ((p.status=='ok')==p.ready).all()
 c=load(D/'counts605.csv').rename(columns={'missing':'missing_x','changed':'different'})
 c['signal']=c.rule.str[0]
 c=c.drop(columns=['no_table']).merge(p.loc[p.x==0,cols+['signal','status']],on=cols+['signal'],validate='many_to_one')
 table('counts',c.drop(columns='signal'),load(A/'counts.csv'),cols+['rule'])
 p=p.drop(columns=['lasts','ready','mass','nh','nd','prob','alt','full','direct','U']).rename(columns={'Ufactor':'U'})
 table('params',p,load(A/'params.csv'),cols+['signal','x'])
 table('groups',load(D/'groups605.csv'),load(A/'groups.csv'),rows+['axis','key'])
 table('gains',load(D/'gains605.csv'),load(A/'gains.csv'),key+['signal'])
 table('decision',load(D/'decision605.csv'),load(A/'decision.csv'),['branch','h','signal'])
 assert not fail,len(fail)
 print('PASS')
if __name__=='__main__':extra()
