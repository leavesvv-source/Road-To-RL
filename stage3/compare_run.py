"""Post-hoc matched examples, not a win rate estimate."""
import gzip, json
from pathlib import Path
from stage2.watch import export_autonomous_replay,render_report_html
seed='D31FEES5E2Y61WRE'
games=[]
for folder,name in [('panel_0500000','50 万步'),('panel','100 万步'),('panel_0100000','10 万步')]:
    with gzip.open(Path('results/stage3/explore')/folder/'games.jsonl.gz') as f:
        r=next(x for x in map(json.loads,f) if x['seed']==seed)
    g=export_autonomous_replay(r)
    g.update(role_label=name)
    games.append(g)
html=render_report_html(dict(title='同一开局，三种结果  ·  蓝牌金注探索组',games=games,overall=dict(total=3)))
i=html.index('  bar.append(')
j=html.index('  const poolBar',i)
html=html[:i]+"""  bar.append(pill('种子 D31FEES5E2Y61WRE'),pill('第 4 步首次分歧'),pill('同局对照 · 不用于估计胜率'));
"""+html[j:]
i=html.index('function renderFooter(){')
j=html.index('\n}',i)
html=html[:i]+"""function renderFooter(){
  txt('footer','挑选了 50 万步模型通关的种子。切换上方模型，点击商店查看第 4 步的首次分歧。50 万步模型直接买入并使用物品，100 万步模型先开卡包。这一处差异不足以单独解释胜负。方向键逐步查看，空格播放或暂停。');"""+html[j:]
Path('replay/million-matched.html').write_text(html)
