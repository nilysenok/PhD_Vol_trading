"""Mandatory W/CW comparison to independently frozen R14, never an input."""
from compare import *
def main():
 assert (OWN/'manifest.csv.gz').is_file()
 old=HERE.parents[0]/'r14/own0';assert (old/'manifest.csv.gz').exists()
 n=0
 for path in sorted(OWN.glob('E*_forecasts.csv.gz')):
  a=read(path);b=read(old/path.name);key=['branch','block','h','ticker','date'];a=keyed(a,key);b=keyed(b,key);assert a.index.equals(b.index)
  for new,previous in [('W','W'),('CW','LW')]:assert np.array_equal(a[new].to_numpy(dtype=np.float64).view(np.uint64),b[previous].to_numpy(dtype=np.float64).view(np.uint64))
  stem=path.name.replace('_forecasts.csv.gz','');a=keyed(read(OWN/f'{stem}_mu.csv.gz'),key);b=keyed(read(old/f'{stem}_mu.csv.gz'),key);assert np.array_equal(a.W.to_numpy(dtype=np.float64).view(np.uint64),b.W.to_numpy(dtype=np.float64).view(np.uint64));n+=len(a)
 print('PASS R15A W/CW andmuW exactly reproduce independent R14 W/LW on',n,'keys, no refitting from old outputs')
if __name__=='__main__':main()
