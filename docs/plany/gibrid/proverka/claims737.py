from run737 import *
frozen('FREEZE737.txt')
for tag in ('decomp','summary'):
 a=load(D/f'{tag}737.csv')
 z=a[a.block.str.contains('Q')]
 print(a[~a.block.str.contains('Q')].to_string(index=False,float_format=lambda x:f'{x:.10g}'))
 if tag=='summary':
  print(z.groupby(['branch','signal','h'])[['support','passed']].sum())
  print(z[z.passed==1].to_string(index=False))
  print(a.groupby(['branch','signal'])[['support','passed']].sum())
  print(a[a.undefined>0].to_string(index=False))
print('PASS')
