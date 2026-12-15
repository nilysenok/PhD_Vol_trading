"""Predicate checks as distinct from low support. No pooling of repeated quarters."""
REQUIRED={'A':['A/U','A/TA'],'B':['B/A','B/TB'],'C':['C/B','C/TC','C/A']}


def evaluate(tags,names,scores,valid_control):
    trials=[]
    external='Q' not in tags['block']
    def write(mechanism,pair,test,value,status):
        trials.append(dict(**tags,mechanism=mechanism,rule=pair,test=test,value=value,status=status))
    for mech,pairs in REQUIRED.items():
        statuses=[]
        for pair in pairs:
            s=scores[0][pair] if scores else {}
            changed=[i for i in names if scores and scores[1][pair,i]['changed']
                     and (pair!='C/TC' or valid_control[i])]
            checks=['m17','J']+(['within'] if external else [])
            if pair=='C/TC':
                checks+=['nondegenerate_gain']
            write(mech,pair,'affected',len(changed),'pass' if changed else 'unavailable')
            for key in checks:
                v=s.get(key)
                status='unavailable' if not changed else 'pass' if v>0 else 'fail'
                statuses.append(status)
                write(mech,pair,key,v,status)
            if external:
                wins=sum(scores[1][pair,i]['m17']>0 for i in changed)
                status=('unavailable' if not changed else 'insufficient_support' if len(changed)<9
                        else 'pass' if wins>=9 else 'fail')
                statuses.append(status)
                write(mech,pair,'wins',wins,status)
        block_status=next((x for x in ('unavailable','insufficient_support','fail') if x in statuses),'pass')
        write(mech,'','block',None,block_status)
    return trials


def summarize(decisions):
    summary=[]
    for mech in REQUIRED:
        statuses=[]
        for branch,threshold in [('E2016',3),('E2018',9)]:
            tests=[r for r in decisions if r['branch']==branch and r['mechanism']==mech and r['test']=='block']
            internal=[r['status'] for r in tests if 'Q' in r['block']]
            ext,=[r['status'] for r in tests if 'Q' not in r['block']]
            assert len(internal)==threshold*4//3
            wins=internal.count('pass')
            n=len(internal)-internal.count('unavailable')
            status='unavailable' if n<threshold else 'pass' if wins>=threshold else 'fail'
            statuses.extend([ext,status])
            for label,v in [('wins',wins),('available',n)]:
                summary.append(dict(branch=branch,block='internal',h=22,mechanism=mech,
                                    rule='',test=label,value=v,status=status))
        summary.append(dict(branch='both',block='all',h=22,mechanism=mech,rule='',test='admission',
                            value=int(all(s=='pass' for s in statuses)),
                            status='pass' if all(s=='pass' for s in statuses) else
                            'fail' if 'fail' in statuses else 'unavailable'))
    return summary
