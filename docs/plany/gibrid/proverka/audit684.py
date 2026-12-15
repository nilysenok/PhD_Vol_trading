from run684 import *
enforce('FREEZE684.txt')
k=key+['coef']
def load(path):return pd.read_csv(path,dtype={'block':str},float_precision='round_trip').set_index(k).sort_index()
mine=load(D/'sensitivity684.csv');their=load(D.parent/'early_684/sensitivity.csv')
assert mine.index.is_unique and mine.index.equals(their.index) and set(mine.columns)==set(their.columns)
for col in mine:
 diff=abs(mine[col]-their[col])
 print(col,len(diff),diff.max())
 assert (diff<=(0 if col=='dates' or col.endswith('flip') else 1.e-9*(1+abs(mine[col])))).all()
print('PASS')
