"""Unique training seed stream for a new experiment. Excludes all previous seed pools."""
import json,random,gzip
from pathlib import Path
from stage2.seeds import draw_unique_seeds,load_existing_tape_seeds
def main():
    d=Path('results/stage3'); d.mkdir(parents=True, exist_ok=True)
    exclude=load_existing_tape_seeds(Path("data/blue-8/tapes.jsonl.gz"))
    for p in Path('results/stage2').glob('*_seeds.json'):
        exclude.update(json.loads(p.read_text()))
    seedlist=draw_unique_seeds(random.Random(20261221),120000,exclude.copy())
    assert len(set(seedlist))==120000 and not (set(seedlist)&exclude)
    target=d/'rl_seeds.json'
    if target.exists(): assert json.loads(target.read_text())==seedlist
    else: target.write_text(json.dumps(seedlist))
    print('excluded',len(exclude),'new',len(seedlist))
if __name__=='__main__':main()
