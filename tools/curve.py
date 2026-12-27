"""Build the V3d figure in docs/ from the unrounded gate counts."""
from pathlib import Path
from csv import DictReader

root = Path(__file__).resolve().parents[1]
with (root / 'benchmarks/gate2.csv').open() as f:
    values = {r['experiment']: 100 * int(r['wins']) / int(r['n']) for r in DictReader(f)}

marks = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
ink, muted, blue, orange = '#1E3540', '#50605c', '#155FAB', '#A54722'
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 390" role="img" aria-label="V3d 10M to 100M win rates on 5000 paired games per checkpoint">',
    '<rect width="980" height="390" rx="12" fill="#faf6ee"/>',
    '<g font-family="system-ui, sans-serif">',
]

def label(x, y, t, c=ink, size=15, anchor='middle'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}">{t}</text>')

def px(i):
    return round(112 + i * 90, 2)

def py(v):
    return round(322 - (v - 83.3) * 72, 2)

label(36, 38, 'V3d   /   S8GATE2 (5,000 games)', ink, 20, 'start')
label(660, 37, '●   10M average', blue, 16)
label(848, 37, '◆   Single', orange, 16)

for tick in (83.5, 84.0, 84.5, 85.0, 85.5, 86.0, 86.5):
    h = py(tick)
    svg.append(f'<path d="M84 {h}H944" stroke="#d4cebd" stroke-dasharray="4 4"/>')
    label(74, h + 5, f'{tick:.1f}%', muted, 14, 'end')

for i, m in enumerate(marks):
    label(px(i), 360, f'{m}M', muted, 14)

avg_vals = [values[f'v3d_avg_{m}m+polish'] for m in marks]
sng_vals = [values[f'v3d_{m}m+polish'] for m in marks]

for key, vals, c in [('avg_', avg_vals, blue), ('', sng_vals, orange)]:
    pts = ' '.join(f'{px(i)},{py(v)}' for i, v in enumerate(vals))
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3.2"/>')

for i, (av, sv) in enumerate(zip(avg_vals, sng_vals)):
    x, ya, ys = px(i), py(av), py(sv)
    svg.append(f'<circle cx="{x}" cy="{ya}" r="5.5" fill="{blue}"/>')
    svg.append(f'<path d="M{x} {ys - 7}l7 7 -7 7 -7 -7Z" fill="{orange}"/>')
    # Place the higher value above its marker and the lower value below to prevent overlap.
    if sv >= av:
        label(x, ys - 14, f'{sv:.2f}%', orange, 13)
        label(x, ya + 22, f'{av:.2f}%', blue, 13)
    else:
        label(x, ya - 13, f'{av:.2f}%', blue, 13)
        label(x, ys + 23, f'{sv:.2f}%', orange, 13)

svg.append('</g></svg>')
(root / 'docs/curve.svg').write_text('\n'.join(svg) + '\n')
print('Wrote docs/curve.svg')
