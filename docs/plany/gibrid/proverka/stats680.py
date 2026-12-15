from same680 import *
for y in ('2016','2018'):
 t=a[(a.block==y)&ok]
 print(y,len(t))
 for k in 'SVA':
  print(k,abs(t['R1'+k]-t['R2'+k]).median(),t['del'+k].median(),t['del'+k].max())
print('PASS')
