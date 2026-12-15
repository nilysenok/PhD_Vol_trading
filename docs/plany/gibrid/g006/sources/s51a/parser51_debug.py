from parser51_1 import read as orig
def read(pg,day):
    try:
        return orig(pg,day)
    except Exception:
        print('target',[(w[4],w[0],w[1]) for w in pg.get_text('words') if w[4] in ['2015','2016']])
        print('shape',[(p['type'],len(p['items']),str(p['rect'])) for p in pg.get_drawings() if p['items'][0][0]=='c'][:3])
        raise
