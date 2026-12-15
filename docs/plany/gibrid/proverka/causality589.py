"""Independent K592 maturity: remove or mutate every not-yet-mature target."""
import pandas as pd,numpy as np
import krug589 as a

def main():
 a.EARLY_APPROVED=True;p=a.pairs(a.read_raw('2018-12-31'))
 for cut in (pd.Timestamp('2016-01-01'),pd.Timestamp('2018-01-01')):
  full=a.fit(p,cut);short=a.fit(p[p.tp.lt(cut)].copy(),cut)
  changed=p.copy();changed.loc[changed.tp.ge(cut),['rv','target_jump']]=999999.;mutate=a.fit(changed,cut)
  for alternative in (short,mutate):
   assert full[1]==alternative[1]
   for key,job in full[0][1].items():
    other=alternative[0][1][key]
    for co,val in job['co'].items():np.testing.assert_array_equal(val['beta'],other['co'][co]['beta'])
  print('PASS589 source and trust mature-only',cut.date(),'deletion and mutation exact',flush=True)
if __name__=='__main__':main()
