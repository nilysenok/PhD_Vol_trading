from run750 import *
seal('FREEZE750.txt')
for tag,key in [('market','branch block'),('signatures','branch block h base'),('support','branch block h base ticker'),('gate','branch h base')]:
 def table(f):return load(f).set_index(key.split(),verify_integrity=True).sort_index()
 a=table(D/f'{tag}750.csv');b=table(P/'early_750'/f'{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 print(tag,len(a),list(a.columns),list(b.columns))
 print((a!=b[a.columns]).sum().to_dict())
print('generated pair order',[flags[i]+flags[j] for i,j in pairs])
