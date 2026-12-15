from claims685 import *
z=p.query('h==22')
for k,b in zip('SVA',[[[-34,-399,1141],[-182,-184,-218]],[[-198,-563,977],[3,0,-34]],[[81,-123,-61],[25,-7,48]]]):
 eq((z[[k+t for t in 'CEG']].sub(z[k+'R'],axis=0)*1.e6).round(),b)
eq(((z.AL-z.AR)*1.e6).round(),[79,32])
l=ext('ledger').query("h==22 and rule in ['XP','SR','VR','AR']")
eq((l[['rmse','mae']]*1.e4).round(4),[[4.8334,3.0262],[4.8252,3.0137],[4.8261,3.0154],[4.8294,3.0144],[7.9516,2.6691],[7.9534,2.6812],[7.9528,2.6790],[7.9515,2.6683]])
e=ext('decomposition').query("h==22 and signal=='SR'")
eq((e[['level','sorting','cost','within_date','between_date']]*1e6).round(),[[806,379,99,366,13],[324,-308,218,-75,-233]])
b=ext('decomposition').query("h==1 and block=='2018' and signal=='SR'")
eq((b[['level','cost','within_date','between_date']]*1e6).round(),[[25,1427,3862,1905]])
g=ext('gains').query("h==22 and signal=='SR' and parent=='XP' and block=='2018'")
eq(g[['up','false_up']],[[2516,1799]])
eq((g[['cost','best_v']]*1e6).round(),[[-3626,615]])
eq(a.groupby('block')[['Vbefore','Vafter','Abefore','Aafter']].mean().round(5),[[.12030,.03420,.02368,.01286],[.05989,.02521,.01272,.01032]])
txt=(P/'deep_685/ANALIZ.md').read_text()
assert '1799 ухудшили QLIKE' not in txt
print('text PASS')
