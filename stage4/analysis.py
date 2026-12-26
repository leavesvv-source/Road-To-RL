"""Pair all policies by environment seed; preserve trajectories across checkpoint blocks."""
from pathlib import Path
import json, gzip
import numpy as np

ROOT=Path('results/stage4')
ARMS=('base','econ','build','both')
COLUMNS=('blinds','ante5','ante6','ante8','win')
def read(p):return json.loads(p.read_text())
def sample(p,split):
    seeds=read(Path('results/stage2')/(split+'_seeds.json'))
    with gzip.open(p/'games.jsonl.gz') as f:rows=list(map(json.loads,f))
    assert [r['seed'] for r in rows]==seeds
    assert all(r['verified'] and r['end_reason'] in ('won','lost') and r['stake']==8 and r['back']=='b_blue' for r in rows)
    a=np.array([[r['blinds'],r['ante']>=5,r['ante']>=6,r['ante']>=8,r['end_reason']=='won'] for r in rows],float)
    summary=read(p/'summary.json')
    assert abs(a[:,0].mean()-summary['mean_blinds'])<1e-5 and summary['wins']==a[:,-1].sum()
    return a

def avg(x):return {k:round(float(v),6) for k,v in zip(COLUMNS,x.mean(axis=0))}
def effect(d):
    rng=np.random.default_rng(417)
    bs=np.concatenate([d[rng.integers(len(d),size=(200,len(d)))].mean(1) for _ in range(50)])
    cis=np.quantile(bs,[.025,.975],axis=0)
    return {k:{'mean':round(float(v),6),'interval95':cis[:,i].round(6).tolist() if np.count_nonzero(d[:,i])>=10 else None,'up':int((d[:,i]>0).sum()),'down':int((d[:,i]<0).sum())} for i,(k,v) in enumerate(zip(COLUMNS,d.mean(0)))}
def main():
    final={}
    out={'dev':{},'panel':{},'trends':{},'paired':{},'training':{}}
    for arm in ARMS:
        p=ROOT/arm
        pts={s:sample(p/f'eval_{s:07d}','dev') for s in range(50000,1000001,50000) if (p/f'eval_{s:07d}/summary.json').exists()}
        out['dev'][arm]={s:avg(x) for s,x in pts.items()}
        if len(pts)==20:
            prev=np.mean([pts[s] for s in range(650000,800001,50000)],axis=0)
            late=np.mean([pts[s] for s in range(850000,1000001,50000)],axis=0)
            out['trends'][arm]=dict(previous=avg(prev),late=avg(late),late_minus_previous=effect(late-prev),million_minus_100k=effect(pts[1000000]-pts[100000]))
            logs=list(map(json.loads,(p/'train.jsonl').read_text().splitlines()))
            assert sum(r['batch_used_steps'] for r in logs)==1000000
            assert [r['training_steps'] for r in logs if r['checkpoint']]==list(range(50000,1000001,50000))
            assert all(r['explore_bonus']==0 and np.isfinite(r['approx_kl']) for r in logs)
            out['training'][arm]={k:logs[-1][k] for k in ('training_steps','episodes','wins','update','throughput','elapsed','truncated')}
        if (p/'panel/summary.json').exists():
            x=final[arm]=sample(p/'panel','pilot')
            out['panel'][arm]=avg(x)
            if arm!='base' and 'base' in final:out['paired'][arm+'_vs_base']=effect(x-final['base'])
    if len(final)==4:
        b,e,c,t=[final[a] for a in ARMS]
        out['paired'].update(econ_main=effect(((e-b)+(t-c))/2),build_main=effect(((c-b)+(t-e))/2),interaction=effect((t-c)-(e-b)),both_vs_econ=effect(t-e),both_vs_build=effect(t-c))
    print(json.dumps(out['panel']))
    (ROOT/'contrasts.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
