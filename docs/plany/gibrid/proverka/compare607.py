from base607 import *
def extra():
 cols=['branch','block','h','ticker']
 key=cols[:3]
 inputs=load(D/'inputs607.csv.gz')
 assert inputs.equals(load(D/'inputs603.csv.gz'))
 hist=load(D/'dates607.csv.gz')
 old=load(D/'dates603.csv.gz')
 assert hist[old.columns].equals(old) and hist.drop(columns=['mask','peers','hits','ends','both']).equals(load(D/'dates605.csv.gz'))
 inp=inputs.rename(columns={'Me':'eM','We':'eJtmp','Je':'eJ'}).rename(columns={'eJtmp':'eW'}).drop(columns=['e','u'])
 datekey=['branch','block','ticker','day']
 table('inputs_K606',inp,load(P/'early_603/inputs.csv.gz'),datekey)
 table('inputs',inp,load(A/'inputs.csv.gz'),datekey)
 for name in ['early_603','early_607']:
  table('past_'+name,hist[old.columns].drop(columns='s'),load(P/name/'past.csv.gz'),cols+['v'])
 middle=hist.drop(columns=['z','k','mask','peers','hits','ends','both'])
 table('peers',hist[cols+['v','mask','peers','hits','ends','both']],load(A/'peers.csv.gz'),cols+['v'])
 table('middle',middle,load(A/'middle.csv.gz'),cols+['v'])
 p=load(D/'params607.csv')
 p['status']=np.select([p.n<22,(p.nd==0)|(p.nd==p.n),(p.nh==0)|(p.nh==p.n),(p.nx==0)|(p.nx==p.n)],['short','end','mid','x'],'ok')
 assert ((p.status=='ok')==p.ready).all()

 c=load(D/'counts607.csv').rename(columns={'missing':'missing_x','changed':'different'})
 c['signal']=c.rule.str[0]
 c=c.drop(columns=['no_table']).merge(p.loc[(p.x==0)&(p['mode']=='A'),cols+['signal','status']],on=cols+['signal'],validate='many_to_one')
 table('counts',c.drop(columns='signal'),load(A/'counts.csv'),cols+['rule'])
 ids=cols+['signal','x']
 fixed=p.loc[p['mode']=='A',ids+['last','nx','n','a','b','status',*'RAPQCDZ']]
 ext=p.pivot(index=ids,columns='mode',values=['n00','n01','n10','n11','q','r','l','qx','rx','lx','level','phi'])
 ext.columns=[b+'_'+{'level':'f','phi':'contrast'}.get(a,a) for a,b in ext.columns]
 tab=fixed.merge(ext.reset_index(),on=ids,validate='one_to_one')
 table('params',tab,load(A/'params.csv'),ids)
 table('groups',load(D/'groups607.csv'),load(A/'groups.csv'),rows+['axis','key'])
 table('gains',load(D/'gains607.csv'),load(A/'gains.csv'),key+['signal'])
 table('decision',load(D/'decision607.csv'),load(A/'decision.csv'),['branch','h','signal'])
 assert not fail,len(fail)
 print('PASS')
if __name__=='__main__':extra()
