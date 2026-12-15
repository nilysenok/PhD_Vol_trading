from base604 import *
def extra():
 cols=['branch','block','h','ticker']
 key=cols[:3]
 inputs=load(D/'inputs604.csv.gz')
 assert inputs.equals(load(D/'inputs603.csv.gz'))
 hist=load(D/'dates604.csv.gz')
 old=load(D/'dates603.csv.gz')
 assert hist[old.columns].equals(old)
 inp=inputs.rename(columns={'Me':'eM','We':'eJtmp','Je':'eJ'}).rename(columns={'eJtmp':'eW'}).drop(columns=['e','u'])
 datekey=['branch','block','ticker','day']
 table('inputs_K606',inp,load(P/'early_603/inputs.csv.gz'),datekey)
 table('inputs',inp,load(A/'inputs.csv.gz'),datekey)
 for name in ['early_603','early_604']:
  table('past_'+name,hist[old.columns].drop(columns='s'),load(P/name/'past.csv.gz'),cols+['v'])
 layer=hist.drop(columns=['s','k','C']).rename(columns={'complete':'full','E':'e'})
 table('layers',layer,load(A/'layers.csv.gz'),cols+['v'])
 p=load(D/'params604.csv')
 p['status']=np.select([p.n<22,p.hits==0,p.hits==p.n,(p.n0==0)|(p.n1==0)],['short','empty','all','constant'],'ok')
 assert ((p.status=='ok')==p.ready).all()
 p['rule']=p.signal+p['mode']
 c=load(D/'counts604.csv').rename(columns={'missing':'missing_x','changed':'different'})
 c['base']=c.rule.str[0]+c.rule.str[1].replace({'E':'R','Q':'R','O':'R'})
 c=c.drop(columns=['no_table']).merge(p[cols+['rule','status']].rename(columns={'rule':'base'}),on=cols+['base'],validate='many_to_one')
 table('counts',c.drop(columns='base'),load(A/'counts.csv'),cols+['rule'])
 p=p.drop(columns=['lasts','ready','signal','mode','p','m','theta','q0','q1']).rename(columns={'hits':'k','mass':'total','r':'residual','hits0':'k0','hits1':'k1','mass0':'r0','mass1':'r1','Q0':'q0','Q1':'q1','O0':'o0','O1':'o1'})
 table('params',p,load(A/'params.csv'),cols+['rule'])
 table('groups',load(D/'groups604.csv'),load(A/'groups.csv'),rows+['axis','key'])
 table('gains',load(D/'gains604.csv'),load(A/'gains.csv'),key+['signal'])
 table('decision',load(D/'decision604.csv'),load(A/'decision.csv'),['branch','h','signal'])
 assert not fail,len(fail)
 print('PASS')
if __name__=='__main__':extra()
