"""Round38 diagnostics: common preserved metrics and legacy control links."""
import numpy as np
import cel_doc37c as C37
import cel_doc33c as C33
import cel_doc38b as B38
import cel_grid38 as G38
import cel_doc14 as D14
import cel_run as R
import cel_dannye as D

def small_rows(ids,names,path_of):
    out=[]
    for n in names:
        w=R.load_series(path_of(n))[0]
        use=w.dates>=np.datetime64(D.EVAL_START.date())
        live=(np.abs(w.P)>0)&w.M&use[:,None]
        counts=live.sum(axis=0)
        shares=[100*np.mean((w.G-w.C)[live[:,j],j]>0) for j in range(len(counts)) if counts[j]>0]
        large=[100*np.mean((w.G-w.C)[live[:,j],j]>0) for j in range(len(counts)) if counts[j]>=30]
        a=float(np.mean(shares)) if shares else 0.
        b=float(np.mean(large)) if large else 0.
        out.append([ids[n],f'{a:.3f}',f'{b:.3f}',f'{b-a:+.3f}',str(int(((counts>0)&(counts<30)).sum()))])
        for j in range(len(counts)):
            if 0<counts[j]<30: out.append([ids[n]+'<30',D.TICKERS[j],str(int(counts[j])),'',''])
    return out

def sections(ids,nodes,path_of,stats):
    blk=B38.block
    out=C33.sections(ids,nodes,path_of,stats)
    out += ['Связь с S4x','',blk(['id','корр.','общ.дн','сост≠S4x'],C37.link_rows(ids,nodes,path_of,stats))]
    out += ['Без бумаг с <30 днями (справочно)','',blk(['id','все','≥30','разн.','<30'],small_rows(ids,nodes,path_of))]
    links=[]
    for n in nodes:
        overlap,corr=D14.overlap(path_of(n),path_of(G38.CONTROL))
        links.append([ids[n],f'{corr:.4f}',f'{100*overlap:.2f}'])
    out += ['Связь с контролем wpa252','',blk(['id','корр.','общ.дн%'],links)]
    out += ['Пустые места и состав','',blk(['id','пустых','S4x','сост≠S4x'],C37.wp_rows(ids,nodes,stats))]
    return out

def definitions(by,ids,nodes,path_of):
    out=[]
    for n in nodes:
        w=R.load_series(path_of(n))[0]
        use=w.dates>=np.datetime64(D.EVAL_START.date())
        active=((abs(w.P)>0)&w.M&use[:,None]).any(axis=0).sum()
        out.append([ids[n],f"{by.loc[n,'wr']:.3f}",f"{by.loc[n,'wr_t']:.3f}",str(int(active))])
    return B38.block(['id','mean17 wr','active wr_t','активных'],out)
