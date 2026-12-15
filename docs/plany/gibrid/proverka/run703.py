from pre703 import *
if __name__=='__main__':
 frozen('PREFREEZE703.txt')
 assert (D/'AUDIT703_0.txt').read_text().endswith('PASS\n')
 snapshots=list(restore())
 ref=pd.read_csv(D/'coverage703.csv')
 pd.testing.assert_frame_equal(pd.DataFrame([x for *_,rows in snapshots for x in rows]),ref,check_dtype=False,check_exact=True)
 records={}
 for meta,ax,days,snapshot,rows in snapshots:
  views=link(meta,ax,days,snapshot)
  for annual in views['annual']:
   assert annual['usable']==sum(x['usable'] for x in rows if x['h']==annual['h'])
  for tag,items in views.items():records.setdefault(tag,[]).extend(items)
 for tag,length in dict(annual=18,triples=102,counts=7344,contrasts=324).items():
  assert len(records[tag])==length
  write(tag,records[tag]);print(tag,length)
 print('PASS')
