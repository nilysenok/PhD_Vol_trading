from release743 import *
seal('FREEZE743.txt')
x=load(D/'ledger743.csv')
t=x[~x.block.str.contains('Q')].copy()
t['frac']=t.changed/t.requests
t['eqratio']=t.equal_cost/t.cost
print(t.drop(columns=['sha256','branch']).to_string(index=False,float_format=lambda x:f'{x:.10g}'))
print(x.groupby('rule')[['changed','requests','clipped']].sum())
q=load(D/'groups743.csv')
for (b,h,s,ax),d in q[q.rule.str.endswith('T')].groupby(['block','h','rule','axis']):
 a=d.pivot(index='key',columns='base',values=['gain_end','gain_both'])
 print(b,h,s,ax,len(a),a[(a>1.e-12).all(axis=1)].index.tolist())
