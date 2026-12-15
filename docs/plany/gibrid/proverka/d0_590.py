"""K593 direct independent D0 resampling after admission."""
import sys,importlib.util
import full590 as f
sys.path.insert(0,str(f.ROOT/'g006/checks/d0'))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
if __name__=='__main__':
 assert (f.ROOT/'proverka/VERDIKT_EARLY_590.md').exists()
 f.install(f.s.clock.old.load('krug507'))
 a=load('d0_ind590',f.ROOT/'g006/checks/d0/audit.py');c=load('d0_comp590',f.ROOT/'g006/checks/d0/compare.py');c.a=a;a.OUT=f.ROOT/'proverka';a.main((590,));c.main((590,))
