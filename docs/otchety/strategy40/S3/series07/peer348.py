import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=set(p.base)
    if i<26:
        return team
    v=d['c'][i-26:i]
    members=[j for j in range(17) if d['fresh'][i-26:i,j].all()
             and np.isfinite(v[:,j]).all() and min(v[:,j])>0]
    if len(members)<9:
        return team
    def move(j,a,b):
        return round(v[b,j]/v[a,j],12)
    t=min(range(6,21),key=lambda q:np.median([move(j,5,q) for j in members]))
    cohort=[j for j in members if move(j,5,t)<1]
    if len(cohort)<=len(members)//2:
        return team
    when={j:next((h for h in range(t+1,26) if move(j,5,h)>=1),99) for j in cohort}
    count=lambda h:sum(b<=h for b in when.values())>len(cohort)//2
    for j in set(cohort)&team:
        if not d['k'][i-1,j] or bool(held[-1,j])!=(key in ('C','F','J')):
            continue
        if key in ('A','D','G'):
            single=when[j]==25
            many=count(25) and not count(24)
            skip={'A':single and many,'D':single,'G':many}[key]
        elif key in ('B','E','I'):
            fast=max(cohort,key=lambda q:move(q,t,25))
            low=min(cohort,key=lambda q:move(q,5,t))
            alone=all(when[j]<when[q] for q in cohort if j!=q)
            save=j==fast and (key=='E' or (key=='B' and alone and when[low]>25))
            skip=not count(25) and when[j]<99 and not save
        else:
            prior=max(cohort,key=lambda q:move(q,0,5))
            skip=when[j]==99 and (count(25) or key=='J') and (key=='F' or j==prior)
        if skip:
            team.remove(j)
            trace[j]=1
    return team
