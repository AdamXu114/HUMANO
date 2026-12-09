(() => {
  'use strict';
  const root = document.getElementById('benchmark');
  const data = window.HUMANO_LEADERBOARD_DATA;
  if (!root || !data) return;
  const valid = v => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 100;
  const complete = (row, board) => valid(row.reportedAverage) && Array.isArray(row.scores) && Array.isArray(board.columns) && row.scores.length === board.columns.length && board.columns.every((_, i) => valid(row.scores[i]));
  const make = (tag, cls, text) => { const el = document.createElement(tag); if(cls) el.className=cls; if(text !== undefined) el.textContent=text; return el; };
  for (const target of root.querySelectorAll('[data-hb-split]')) {
    const split = target.dataset.hbSplit;
    const joint = target.dataset.hbProtocol === 'joint';
    const limit = joint ? 2 : 3;
    const board = joint ? data.benchmark?.joint?.[split] : data.published?.[split === 'id' ? 'idResults' : 'oodResults'];
    if (!target || !Array.isArray(board?.rows)) continue;
    const ranked = board.rows.filter(row=>complete(row,board)).sort((a,b)=>b.reportedAverage-a.reportedAverage || a.model.localeCompare(b.model));
    const top = ranked.map(row=>({row,rank:1+ranked.filter(other=>other.reportedAverage>row.reportedAverage).length})).filter(item=>item.rank<=limit);
    target.replaceChildren();
    if (!top.length) {target.append(make('p','','No complete results published yet.'));continue;}
    const list = make('ol'); list.setAttribute('aria-label',`Top ${limit} ranked places by 100-task average`);
    for(const {row,rank} of top){
      const li=make('li'), number=make('span','hb-rank',String(rank).padStart(2,'0')); number.dataset.rank=String(rank);number.setAttribute('aria-label',`Rank ${rank}`);
      const origin=data.modelOrigins?.[row.model] || {};
      const identity=make('span','hb-identity');
      if(typeof origin.logo==='string' && /^assets\/model-logos\/[a-zA-Z0-9_.-]+\.(svg|png|webp|jpg|jpeg)$/i.test(origin.logo)){
        const badge=make('span','hb-logo'), img=make('img');
        img.src=origin.logo;img.alt=origin.name || '';img.width=18;img.height=18;
        img.addEventListener('error',()=>{badge.hidden=true;},{once:true});
        badge.append(img);identity.append(badge);
      }
      const model=make('span','hb-model');
      if(origin.displaySymbol && origin.displaySubscript){model.append(document.createTextNode(origin.displaySymbol),make('sub','',origin.displaySubscript));}else model.textContent=row.model;
      identity.append(model);
      li.append(number,identity,make('span','hb-score',row.reportedAverage.toFixed(1)+'%'));list.append(li);
    }
    target.append(list,make('p','hb-count',`${ranked.length} ranked ${ranked.length===1?'model':'models'} · Top ${limit} places shown (ties included)`));
  }
})();
