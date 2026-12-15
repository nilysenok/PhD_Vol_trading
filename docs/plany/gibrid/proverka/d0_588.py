"""Independent retained D0 direct bootstrap, registered v3 input only."""
import sys
import krug588 as m
sys.path.insert(0,str(m.ROOT/'g006/checks/d0'))
import importlib.util

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

audit=load('d0_independent588',m.ROOT/'g006/checks/d0/audit.py')
compare=load('d0_compare588',m.ROOT/'g006/checks/d0/compare.py');compare.a=audit
if __name__=='__main__':
 assert (m.ROOT/'proverka/VERDIKT_EARLY_588.md').exists()
 m.install_reader(m.clock.old.load('krug507'))
 audit.OUT=m.ROOT/'proverka'
 audit.main((588,));compare.main((588,))
