from base602 import *
from export602 import views
def extra():
 panels=views()
 keys=dict(inputs=['branch','block','day','ticker'],past=['branch','block','h','v','ticker'],
           params=rows+['ticker'],counts=rows+['ticker'],gains=rows[:3]+['signal'],
           transfer=rows[:3]+['signal'],groups=rows+['axis','key'],decision=['branch','h','signal'])
 for tag,frame in panels.items():
  if tag in ('params','counts'):
   assert frame.rule.str.endswith('R').all()
   frame.rule=frame.rule.str[:-1]
  if tag=='gains':frame.signal=frame.signal+'R'
  ext='.csv.gz' if tag in ('inputs','past') else '.csv'
  table(tag,frame,load(A/(tag+ext)),keys[tag])
 assert not fail,len(fail)
 print('PASS')
if __name__=='__main__':extra()
