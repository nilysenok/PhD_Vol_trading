from run723 import *
frozen('FREEZE723.txt')
k=['branch','block','h','rule']
def own(tag):return load(D/(tag+'723.csv'))
def compare(tag):
 index=k+(['ticker'] if tag=='profile' else ['axis','key'])
 a=own(tag).set_index(index,verify_integrity=True).sort_index()
 b=load(P/f'early_723/{tag}.csv').set_index(index,verify_integrity=True).sort_index()
 print(tag,len(a),len(b))
 assert a.index.equals(b.index),(a.index.difference(b.index),b.index.difference(a.index))
 assert set(a)==set(b),set(a)^set(b)
 assert a.n.equals(b.n)
 for col in a:
  print(col,abs(a[col]-b[col]).max())
  check(a[col],b[col])
if __name__=='__main__':
 for tag in ('parts','profile'):compare(tag)
 print('PASS')
