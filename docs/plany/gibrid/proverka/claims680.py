from numbers680 import *
print(hashlib.sha256((P/'deep_680/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_array_equal
gr=ext('graph')
eq(gr.groupby('block').ready.sum(),[4284,4318])
d=[]
for y in ('2016','2018'):
 t=gr[gr.block==y]
 for k in 'SVA':d.append([abs(t['R1'+k]-t['R2'+k]).median(),t['del'+k].median()])
eq(np.round(d,6),[[.004894,.002989],[.007997,.012904],[.006632,.005171],[.008325,.004601],[.011538,.012563],[.006875,.005965]])
eq(u[['SR','VR','AR']].round(),[[-105,560,-8],[-524,-7,-287],[139,-66,-1100],[-1184,4107,448],[1358,743,0],[1946,637,-462]])
assert round(u.AR.iloc[4],2)==-.09
print(z.loc[('2016',1),['P','VR']].to_string(float_format='%.10f'))
eq(z.loc[('2016',1),['P','VR']].round(6),[.257732,.261629])
assert (z.VL>z.VR).iloc[[0,3]].all()
assert round(u.VC.iloc[3])==-1545
for c,y in zip('LGC',[[-48,-628],[-29,-229],[449,1647]]):
 eq(((z['S'+c]-z.SR)*1e6).iloc[[2,5]].round(),y)
eq((l[['rmse','mae']]*1.e4).values.reshape(2,4,2).transpose(0,2,1).reshape(4,4).round(4),[[4.8334,4.8329,4.8380,4.8394],[3.0262,3.0287,3.0368,3.0278],[7.9516,7.9509,7.9507,7.9526],[2.6691,2.6484,2.6640,2.6603]])
eq(q.capped,[0,0,0,0,16,0])
eq(q.xs('SR',level='rule').theta.round(5),[.00749,.06803])
eq(r[e.signal=='SR'].round(),[[-367,536,29,69,467],[-671,5812,3195,225,5587]])
eq(r.iloc[[1,4,2,5]].within_date.round(),[381,835,-562,-545])
a=g[g.signal=='SR']
eq(a[['up','false_up']],[[2961,2132],[2130,1495]])
eq((a[['cost','best_v']]*1e6).round(),[[-1352,84],[-7781,1005]])
assert '12 passed' in (P/'deep_680/tests_680.txt').read_text()
print('all PASS')
