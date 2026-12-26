"""Build the V3d figure in docs/ from the unrounded gate counts."""
from pathlib import Path
from csv import DictReader
root = Path(__file__).resolve().parents[1]
with (root/'benchmarks/gate2.csv').open() as f:
    values = {r['experiment']:100*int(r['wins'])/int(r['n']) for r in DictReader(f)}
ink, muted, blue, orange = '#1E3540', '#50605c', '#155FAB', '#A54722'
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 336" role="img" aria-label="V3d win rates on 5000 paired games per checkpoint">',
     '<rect width="920" height="336" rx="12" fill="#faf6ee"/>',
     '<g font-family="system-ui, sans-serif">']
def label(x,y,t,c=ink,size=17,anchor="middle"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}">{t}</text>')
def y(v):
    return round(269-(v-83.4)*164,2)
label(35,38,"V3d   /   S8GATE2",ink,21,"start")
label(565,37,"●   10M average",blue,18)
label(779,37,"◆   Single",orange,18)
for tick in (83.5,84,84.5):
    h=y(tick)
    svg.append(f'<path d="M104 {h}H880" stroke="#d4cebd" stroke-dasharray="4 4"/>')
    label(88,h+6,f"{tick:.1f}%",muted,16,"end")
for i in range(4):
    label(174+i*214,309,f"{(i+1)*10}M",muted)
for key,c,offsets in [('avg_',blue,[27,30,-15,-15]),('',orange,[-15,-15,28,28])]:
    data=[values[f'v3d_{key}{m}m+polish'] for m in (10,20,30,40)]
    pts=' '.join(f'{174+i*214},{y(v)}' for i,v in enumerate(data))
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3.5"/>')
    for i,v in enumerate(data):
        x,h=174+i*214,y(v)
        if key:
            svg.append(f'<circle cx="{x}" cy="{h}" r="6" fill="{c}"/>')
        else:
            svg.append(f'<path d="M{x} {h-8}l8 8 -8 8 -8 -8Z" fill="{c}"/>')
        label(x,h+offsets[i],f"{v:.2f}%",c,18)
svg.append('</g></svg>')
(root/'docs/curve.svg').write_text('\n'.join(svg)+'\n')
