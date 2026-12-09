import published from '../../assets/data/benchmark_results.json';
import benchmark from './benchmark.json';

const table=document.querySelector('#leaderboard-table');
const search=document.querySelector('#benchmark-search');
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let protocol='per-suite',split='id',sort='average',descending=true;
const baseline={organization:'Symbiosis Robotics Team',date:'2026-11-30',paper:'https://arxiv.org/pdf/2611.41337',details:'Technical report, Tables 2–3. 25 rollouts per task per setting. Averages are reported as published; seed and checkpoint details are not recorded in this leaderboard.'};
function render(){
 const source=protocol==='joint'?benchmark.joint[split]:published[split==='id'?'idResults':'oodResults'];
 const value=r=>sort==='average'?r.reportedAverage:r.scores[Number(sort)];
 const rows=source.rows.map(r=>({...r,...(protocol==='per-suite'?baseline:{}),...r}));
 const ranked=[...rows].sort((a,b)=>b.reportedAverage-a.reportedAverage);
 const filtered=rows.filter(r=>`${r.model} ${r.organization||''}`.toLowerCase().includes(search.value.trim().toLowerCase())).sort((a,b)=>(descending?-1:1)*(value(a)-value(b)));
 const heading=(name,key)=>`<th scope="col" aria-sort="${sort===key?(descending?'descending':'ascending'):'none'}"><button data-sort="${key}">${esc(name)} ${sort===key?(descending?'↓':'↑'):'↕'}</button></th>`;
 table.innerHTML=`<thead><tr><th scope="col">RANK</th><th scope="col">MODEL / SUBMITTING TEAM</th>${heading('AVG.','average')}${source.columns.map((c,i)=>heading(c,String(i))).join('')}<th scope="col">RESULT DETAILS</th></tr></thead><tbody>${filtered.map(r=>`<tr><td class="rank-cell">${ranked.findIndex(x=>x.reportedAverage===r.reportedAverage)+1}</td><td class="model-cell"><strong>${esc(r.model)}</strong><small>${esc(r.organization||'Not provided')}</small></td><td class="overall-col">${r.reportedAverage.toFixed(1)}</td>${r.scores.map(v=>`<td>${v.toFixed(1)}</td>`).join('')}<td class="submission-cell"><details><summary>${esc(r.date||'Details')}</summary><p>${esc(r.details||'No additional evaluation details provided.')}</p>${r.paper?`<a href="${esc(r.paper)}" target="_blank" rel="noopener noreferrer">Report ↗</a>`:''}${r.code?` · <a href="${esc(r.code)}" target="_blank" rel="noopener noreferrer">Code ↗</a>`:''}</details></td></tr>`).join('')||`<tr><td colspan="${source.columns.length+4}" class="benchmark-empty"><strong>${rows.length?'No matching submissions':'Results forthcoming'}</strong><p>${rows.length?'Try another model or institution.':`No published ${protocol==='joint'?'Joint':'Per-Suite'} ${split.toUpperCase()} results yet.`}</p></td></tr>`}</tbody>`;
 document.querySelector('#benchmark-count').textContent=`${filtered.length} / ${rows.length} submissions · Success rate (%)`;
 document.querySelectorAll('[data-protocol]').forEach(b=>{b.classList.toggle('active',b.dataset.protocol===protocol);b.setAttribute('aria-pressed',String(b.dataset.protocol===protocol))});
 document.querySelectorAll('[data-results-tab]').forEach(b=>{b.classList.toggle('active',b.dataset.resultsTab===split);b.setAttribute('aria-pressed',String(b.dataset.resultsTab===split))});
}
document.querySelectorAll('[data-protocol]').forEach(b=>b.addEventListener('click',()=>{protocol=b.dataset.protocol;render()}));
document.querySelectorAll('[data-results-tab]').forEach(b=>b.addEventListener('click',()=>{split=b.dataset.resultsTab;sort='average';descending=true;render()}));
search.addEventListener('input',render);
table.addEventListener('click',event=>{const button=event.target.closest('[data-sort]');if(!button)return;descending=sort===button.dataset.sort?!descending:true;sort=button.dataset.sort;render()});
render();
