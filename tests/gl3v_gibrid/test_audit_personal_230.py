from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('personal',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/audit_personal_230.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def test_population_std_missing_flags_and_change_threshold():
 p=pd.DataFrame({'ticker':['A','A'],'w':[0.,1.],'Wnew':[1e-13,.5],'C':[1.,3.],'state':[1,1]})
 papers,summary=a.describe(p);r=papers.loc['A']
 assert r.std_C==1 and r.N_jump==2 and r.C_jump==2
 assert r.N_volume==0 and np.isnan(r.C_volume)
 assert r.active==.5 and r.active_new==1 and r.changed==.5
 assert summary['papers']==1

def test_summary_delta_uses_rows_not_paper_average():
 p=pd.DataFrame({'ticker':['A','B','B','B'],'w':[0.]*4,'Wnew':[1.,0.,0.,0.],'C':[1.]*4,'state':[0]*4})
 papers,summary=a.describe(p)
 assert summary['abs_delta']==.25 and summary['papers']==1
