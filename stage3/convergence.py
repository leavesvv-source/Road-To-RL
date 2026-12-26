"""Same-seed contrasts for frozen checkpoint policies. No evaluation or tuning."""
import json, gzip, math
from pathlib import Path
import numpy as np
from stage2.seeds import load_existing_tape_seeds

root=Path('results/stage3')
old=root.parent/'stage2'
arms=['plain','explore']
fields=['blinds','ante5','ante8','wins']
read=lambda p:json.loads(p.read_text())
dev,pilot=[read(old/(x+'_seeds.json')) for x in ['dev','pilot']]
def validate_seeds():
    used=load_existing_tape_seeds(Path('data/blue-8/tapes.jsonl.gz'))
    for p in [*old.glob('*_seeds.json'), root/'rl_seeds.json',root.parent/'sanity_seeds.json']:
        s=read(p)
        assert len(s)==len(set(s)) and not (set(s)&used),p
        used.update(s)

def load(d,seq):
    summary=read(d/'summary.json')
    with gzip.open(d/'games.jsonl.gz') as f:
        rows=list(map(json.loads,f))
    n=len(seq)
    assert len(rows)==summary['n']==summary['verified_count']==n
    by={r['seed']:r for r in rows}
    assert set(by)==set(seq)
    for r in rows:
        assert r['verified'] and r['end_reason'] in ['won','lost'] and r['back']=='b_blue' and r['stake']==8
        assert (r['end_reason']=='won')==(r['ante']>=9 and r['final_phase']=='round_eval' and r['g_won'])
    x=np.asarray([[r['blinds'],r['ante']>=5,r['ante']>=8,r['end_reason']=='won'] for r in map(by.get,seq)],float)
    assert x[:,3].sum()==summary['wins'] and abs(x[:,0].mean()-summary['mean_blinds'])<1e-5
    return x

def stats(x):
    return dict(zip(fields,x.mean(0).round(6).tolist()))

def contrast(a,b):
    # Resample entire world seeds together across policies, metrics and time points.
    delta=a-b
    rng=np.random.default_rng(17)
    dist=np.concatenate([delta[rng.integers(len(a),size=(250,len(a)))].mean(1) for _ in range(40)])
    out={}
    for i,k in enumerate(fields):
        # Omit degenerate intervals for rare events and give paired discordant counts.
        v=delta[:,i]; higher=int((v>0).sum()); lower=int((v<0).sum())
        interval=np.quantile(dist[:,i],[.025,.975]).round(6).tolist() if higher+lower>=10 else None
        out[k]=dict(diff=round(float(v.mean()),6),ci95=interval,higher=higher,lower=lower)
    return out

def main():
    validate_seeds()
    summary={'dev':{},'paired':{},'panel':{},'training':{}}
    panel={}
    for ref in ['baseline','plain_100k','explore_100k']:
        d=root/'reference'/ref
        if (d/'panel/summary.json').exists():panel[ref]=load(d/'panel',pilot)
    for arm in arms:
        d=root/arm
        points={i:load(d/f'eval_{i:07d}',dev) for i in range(50000,1000001,50000) if (d/f'eval_{i:07d}/summary.json').exists()}
        base=load(root/'reference/baseline/eval_0100000',dev)
        summary['dev'][arm]={s:stats(x) for s,x in {0:base,**points}.items()}
        if 1000000 in points:
            assert len(points)==20
            late=np.mean([points[s] for s in range(850000,1000001,50000)],0)
            early=np.mean([points[s] for s in range(650000,800001,50000)],0)
            summary['paired'][arm+'_late_minus_previous']=contrast(late,early)
            summary['paired'][arm+'_1m_minus_800k']=contrast(points[1000000],points[800000])
            summary['paired'][arm+'_1m_minus_100k']=contrast(points[1000000],points[100000])
            summary['dev'][arm].update(previous=stats(early),late=stats(late))
        for step in (100000,500000):
            loc=d/f'panel_{step:07d}'
            if (loc/'summary.json').exists():
                panel[arm+f'_current_{step}']=load(loc,pilot)
        if (d/'panel/summary.json').exists():
            panel[arm]=load(d/'panel',pilot)
            log=list(map(json.loads,(d/'train.jsonl').read_text().splitlines()))
            assert [p['training_steps'] for p in log if p['checkpoint']]==list(range(50000,1000001,50000))
            assert sum(p['batch_used_steps'] for p in log)==1000000 and log[-1]['training_steps']==1000000
            assert all(math.isfinite(x) for r in log for x in r.values() if isinstance(x,float))
            for kind in ('policy','resume'):assert len(list(d.glob(kind+'_*.pt')))==20
            summary['training'][arm]={k:log[-1][k] for k in ('training_steps','collected_steps','episodes','wins','truncated','update','throughput','elapsed','explore_bonus')}
            summary['training'][arm]['rollout_fraction']=sum(p['rollout_sec'] for p in log)/log[-1]['elapsed']
            for other in ['baseline',arm+'_100k',arm+'_current_100000',arm+'_current_500000']:
                summary['paired'][arm+'_panel_minus_'+other]=contrast(panel[arm],panel[other])
    if all(k in panel for k in arms):
        summary['paired']['explore_panel_minus_plain']=contrast(panel['explore'],panel['plain'])
    summary['panel']={k:stats(x) for k,x in panel.items()}
    (root/'contrasts.json').write_text(json.dumps(summary,indent=2))
    print(summary['panel'],summary['training'])
    for k,c in summary['paired'].items():print(k,c['blinds'],c['ante8'])
if __name__=='__main__': main()
