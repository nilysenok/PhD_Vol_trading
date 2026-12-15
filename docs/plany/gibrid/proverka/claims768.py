from run768B import *
t=load(D/'annual768.csv').query("branch=='T2019'")
a=t.columns[3:12].tolist()
print(t[a].sum())
for k in ['year','ticker']:print(t.groupby(k)[a].sum().to_string())
z=load(D/'support768.csv')
print(z.query("branch=='T2019' and (active==0 or strict==0)").drop(columns=['branch','sha256','last','names','days','n','personal']).to_string(index=False))
print(z.query('block in ["2016","2018"]').drop(columns=['branch','sha256','last','names','days','n','personal']).to_string(index=False))
