from audit671 import *
print(hashlib.sha256((P/'deep_671/ANALIZ.md').read_bytes()).hexdigest())
law=use('maps671');support=use('support671');peaks=use('peaks671')
assert len(law)==306 and len(support)==144 and support.active.sum()==96
for (br,signal,h),x in support.groupby(['branch','signal','h']):
 assert x.active.sum()==(0 if signal=='A' and h==1 else (2 if br=='full' else 10))
 assert x.iloc[1].daysR=={1:58,5:54,22:37}[h]
print('all minimum',law[['n00','n01','n10','n11']].min())
print('bound cases')
print(law[law.boundary+law.bound0+law.bound1>0][['branch','block','ticker','n','n00','n01','n10','n11','rho','r0','r1']].to_string(float_format='%.12f'))
print('peak',peaks[peaks.h.eq(22)&peaks.block.str.contains('Q')].groupby('signal').peakR.max().to_string(float_format='%.12f'))
print('A U max h1',peaks[peaks.h.eq(1)&peaks.signal.eq('A')].peakU.max())
print('metas',use('personal671').query("branch=='full' and block=='2015Q2' and ticker=='IRAO' and rule=='R'"))
