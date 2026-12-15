from pre687 import *
def sheet(tag):return pd.read_csv(D/(tag+'687.csv'),dtype={'block':str},float_precision='round_trip')
for tag in ['signatures','support','repeat','geometry','gradient']:
 a=sheet(tag)
 k=a.block.replace('2016','2016Q1')
 first=a[a.branch=='full'].drop(columns=['branch','block']).reset_index(drop=True)
 second=a[(a.branch!='full')&k.isin(k[a.branch=='full'])].drop(columns=['branch','block']).reset_index(drop=True)
 pd.testing.assert_frame_equal(first,second,check_exact=True)
 print(tag,'all',len(a),'overlap',len(first),'unique',len(a)-len(first))
t=sheet('support')
for frame in (t,t[t.branch!='full']):
 a=frame[frame.active]
 print('full_dates=',a.complete.sum(),'nodes=',a.complete.sum()*51,'cuts=',len(a),'cuts_graphs_terms=',len(a)*12)
 assert ((a.issued-a.complete)==32).all()
 print('maturity+calendar unavailable',a.issued.sum()*17-a.h1.sum(),a.issued.sum()*17-a.h5.sum(),a.issued.sum()*17-a.h22.sum())
print('PASS')
