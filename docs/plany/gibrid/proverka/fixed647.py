from score647 import *
for uri in [P/'early_647/params.csv',D/'params647.csv']:
 frame=load(uri)
 r,e=[frame[frame.rule.str.endswith(t)].copy() for t in 'RE']
 for f in [r,e]:f.set_index(['branch','block','h','ticker',f.rule.str[0]],inplace=True)
 keys=['n','varying','days',*(['center','theta','scale','capped','kkt'] if 'theta' in r else ['center0','theta0','scale0','capped0','kkt0'])]
 assert r[keys].equals(e[keys])
 print(uri.name,'E=R first stage',len(r),keys)
