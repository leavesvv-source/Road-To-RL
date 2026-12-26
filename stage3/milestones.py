"""Larger paired evaluations at fixed milestones. No policy selection."""
import time, json
from pathlib import Path
from stage3.monitor import EvalJob,PersistentEvalPool,run_job,verify_existing_job
def main():
    path=Path('results/stage2/pilot_seeds.json')
    seeds=tuple(json.loads(path.read_text()))
    assert len(set(seeds))==1000
    with PersistentEvalPool(workers=2) as pool:
        for step in (100000,500000):
            for arm in ('plain','explore'):
                base=Path('results/stage3')/arm
                ckpt=base/f'policy_{step:07d}.pt'
                job=EvalJob(arm=arm,step=step,split='panel',checkpoint=ckpt,out_dir=base/f'panel_{step:07d}',seeds_path=path,seeds=seeds)
                while not ckpt.is_file():
                    if (Path('logs')/(arm+'.exit')).exists():raise FileNotFoundError(ckpt)
                    time.sleep(10)
                s=verify_existing_job(job) or run_job(job,pool)
                print(arm,step,{k:s[k] for k in ('n','wins','mean_blinds','reach_ante5_rate','reach_ante8_rate','verified_count')},flush=True)
if __name__=='__main__':main()
