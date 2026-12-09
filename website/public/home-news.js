(() => {
  'use strict';
  const feed = document.getElementById('home-news-feed'), hint = document.getElementById('home-news-hint');
  const data = window.HUMANO_LEADERBOARD_DATA;
  if (!feed || !hint || !data) return;
  const make = (tag, cls, text) => {const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;};
  const external = value => {try {const u=new URL(value);return ['https:','http:'].includes(u.protocol)?u.href:null;}catch{return null;}};
  const types={'BASELINE RELEASE':'Benchmark release','NEW MODEL':'New model','RESULTS UPDATE':'Results update','BENCHMARK UPDATE':'Benchmark update','PROTOCOL RELEASE':'Protocol release','PROJECT RELEASE':'Project release','CODE UPDATE':'Code update','DATASET UPDATE':'Dataset update','DOCUMENTATION UPDATE':'Documentation update'};
  const validScore = n => typeof n==='number' && Number.isFinite(n) && n>=0 && n<=100;
  const entries=[...(data.updatesFeed||[]).map(e=>({...e,leaderboard:true})),...(data.projectNews||[]).map(e=>({...e,leaderboard:false}))].sort((a,b)=>String(b.date).localeCompare(String(a.date)));
  const href=(entry,split)=>`./benchmark.html?protocol=${entry.protocol==='joint'?'joint':'per-suite'}&split=${split}#leaderboard`;
  const targetExists=(e,s)=>{const b=e.protocol==='joint'?data.benchmark?.joint?.[s]:e.protocol==='per-suite'?data.published?.[s==='id'?'idResults':'oodResults']:null;return !!e.model&&!!b?.rows?.some(r=>r.model===e.model);};
  feed.replaceChildren();
  for(const e of entries){
    const item=make('article','hn-item'),time=make('time','',String(e.date||'').replaceAll('-','.'));time.dateTime=e.date||'';
    const content=make('div','hn-content'),title=make('div','hn-title');
    title.append(make('span','hn-type',types[String(e.type||'').toUpperCase()]||e.type||'Update'),make('span','hn-type','·'));
    const splits=[...new Set((e.splits||[]).filter(s=>s==='id'||s==='ood'))];
    const target=e.leaderboard?splits.find(s=>targetExists(e,s)):null;
    const label=e.displayTitle||e.title||e.model||'Update';
    const name=make(e.leaderboard?'a':'strong','',label+(e.leaderboard?' ↗':''));
    const origin=data.modelOrigins?.[e.model];
    if(label===e.model && origin?.displaySymbol && origin.displaySubscript){name.replaceChildren(document.createTextNode(origin.displaySymbol),make('sub','',origin.displaySubscript),document.createTextNode(e.leaderboard?' ↗':''));}
    if(e.leaderboard)name.href=target?href(e,target):'./benchmark.html#updates';title.append(name);
    const url=external(e.url);if(url){const a=make('a','hn-source','Source ↗');a.href=url;a.target='_blank';a.rel='noopener noreferrer';title.append(a);}
    content.append(title);if(e.description)content.append(make('p','',e.description));
    const meta=make('div','hn-meta');if(e.protocol)meta.append(make('span','',e.protocol==='joint'?'Joint':'Per-Suite'));
    for(const s of splits){const v=e.averages?.[s],text=(s==='id'?'HUMANO':'HUMANO-Plus')+(validScore(v)?` ${v.toFixed(1)}%`:'');const t=make(e.leaderboard?'a':'span',`hn-split ${s}`,text);if(e.leaderboard)t.href=href(e,s);meta.append(t);}
    if(e.organization)meta.append(make('span','',e.organization));if(meta.childElementCount)content.append(meta);
    item.append(time,content);feed.append(item);
  }
  if(!entries.length)feed.append(make('p','','No news yet.'));
  const sync=()=>{const overflow=feed.scrollHeight>feed.clientHeight+1;feed.tabIndex=overflow?0:-1;hint.hidden=!overflow;if(overflow)hint.textContent=feed.scrollTop+feed.clientHeight>=feed.scrollHeight-2?'Scroll for newer news ↑':'Scroll for earlier news ↓';};
  feed.addEventListener('scroll',sync,{passive:true});if('ResizeObserver' in window)new ResizeObserver(sync).observe(feed);window.addEventListener('resize',sync,{passive:true});sync();
})();
