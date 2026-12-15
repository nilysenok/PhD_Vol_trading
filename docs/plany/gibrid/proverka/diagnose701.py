from review701 import *
for ch in 'SVA':
 print('rule',ch)
 print(pd.DataFrame({r:u[ch+'R']-u[r] for r in [ch+k for k in 'LEGDC']+list('UKJ')+['SR','VR','AR']}).to_string(float_format='%.8f'))
print(ext('audit').query('h==22').to_string(index=False,float_format='%.8f'))
print('PASS')
