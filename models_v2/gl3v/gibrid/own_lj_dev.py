"""Own raw-RV L_J development replay only; historical read is sealed separately."""
import argparse
from .own_lj_gate import DOC,ENDS,preflight


def run(check):
    seal=preflight(check)
    # Authorization and committed source review precede all model/source imports.
    from .screen591 import source
    from .own_lj_core import replay
    from .own_lj_io import store,manifest
    data=DOC/'data'
    if not check:data.mkdir(exist_ok=True)
    records=[]
    for tag,end,year in ENDS:
        frame=source(end)
        for key,arrays in replay(frame,tag,year):
            records.append(dict(key=key,**store(data/(key+'.npz'),arrays,check)))
            print('CHECK' if check else 'WRITE',key,flush=True)
    if len(records)!=54:raise ValueError('54 development keys required')
    # CHECK retains the original verified code/auth commit across unrelated commits.
    manifest(data/'manifest.json',dict(scope='OWN_LJ_DEV_REPLAY_ONLY',seal=seal,
             keys=54,selected_matrices=216,metrics_computed=0,
             final_panels_read=0,oracle_used_as_input=False,records=records),check)
    print('PASS own-LJ development replay; no new metrics or final panel access')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','preflight','run','check'):mode.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    if args.self_test:
        from .own_lj_synthetic import main as synthetic
        synthetic()
    elif args.preflight:
        preflight(False)
        print('PASS own-LJ metadata preflight; no source module imported')
    else:run(args.check)


if __name__=='__main__':main()
