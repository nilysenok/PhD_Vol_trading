from pathlib import Path
import sys,subprocess
root=Path(__file__).resolve().parent
n=sys.argv[1]
for script in ['run','peer/check','detail']:
    subprocess.run([sys.executable,'-B',str(root/(script+'.py')),n],check=True)
