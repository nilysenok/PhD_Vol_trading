from claims686 import *
for k,b in zip('SVA',[[5195,-1259],[2012,-283],[3852,-962]]):
 eq(((z[k+'G']-z[k+'R'])*1.e6).round(),b)
 assert (p[k+'L'].values[[0,1,3,4]]<p[k+'R'].values[[0,1,3,4]]).all()
eq(a.groupby('block')[['Smin','Vmin','Amin']].min().round(3),[[-.348,-.657,-.417],[-.418,-.706,-.417]])
eq(a.groupby('block')[['Smax','Vmax','Amax']].max().round(3),[[.848,.544,.806],[.865,.629,.838]])
b=ext('decomposition').query("h==1 and block=='2018' and signal=='SR'")
eq((b[['level','cost','within_date','between_date']]*1e6).round(),[[-69,1140,3561,2160]])
g=ext('gains').query("h==22 and signal=='VR' and parent=='XP' and block=='2018'")
eq(g[['up','false_up']],[[2524,1814]])
eq((g[['cost','best_v']]*1e6).round(),[[-2765,616]])
print('text PASS')
