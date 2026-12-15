from repeats687 import *
import hashlib
print(hashlib.sha256((P/'deep_687/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_array_equal
eq(t.loc[[1,4,17],['issued','h1','h5','h22','complete']],[[59,976,908,619,27],[250,4223,4155,3866,218],[754,12791,12723,12434,722]])
assert not t.mixed.any() and t[t.active].complete.min()==27
a=sheet('geometry');q=a[a.block.str.contains('Q')];f=a[~a.block.str.contains('Q')]
print(q[q.channel=='A'].cosK.min(),q[q.channel=='A'].cosK.max())
eq(f[['energy','peak','cosK']].round(5),[[.68430,.07843,.81108],[1.10535,.10907,.69461],[.87156,.11154,.98348],[.75036,.09645,1],[.91488,.03676,.91560],[1.42435,.03242,.48960],[1.10907,.02919,.98906],[.97733,.03287,1]])
eq((q.groupby('channel').peak.agg(['min','max']).loc[list(CH)]*100).round(2),[[4.35,11.31],[3.75,14.49],[3.39,14.50],[3.85,12.98]])
eq(f[f.channel=='S'][['identity','interaction','cosV']].round(3),[[.260,.425,.252],[.346,.569,.180]])
eq(f[f.channel=='V'][['term','interaction']].round(3),[[.259,.846],[.290,1.134]])
eq(q[q.channel=='A'].cosK.agg(['min','max']).round(5),[.98346,.99357])
print('all PASS')
