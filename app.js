const $=s=>document.querySelector(s)
const {reports:articles,topics,types,directions}=JSON.parse($('#source').textContent)
const reports=articles.filter(r=>!r.parent)
const byId=new Map(articles.map(r=>[r.id,r]))
const grouped=new Map()
const keys=Object.keys(directions)
for(const r of articles){
 if(!r.parent)continue
 if(!grouped.has(r.parent))grouped.set(r.parent,[])
 grouped.get(r.parent).push(r)
}
for(const [id,parts] of grouped){
 parts.sort((a,b)=>keys.indexOf(a.direction)-keys.indexOf(b.direction))
 if(byId.has(id))continue
 // A daily index stays reachable even if its summary hasn't arrived yet.
 const day=parts[0].date
 const title=day+' · 分方向日报'
 const parent={id,period:day,date:day,title,originalTitle:title,kind:'日报',tags:[],sections:[],waiting:true}
 reports.push(parent)
 byId.set(id,parent)
}
reports.sort((a,b)=>b.date.localeCompare(a.date)||Number(b.kind==='日报')-Number(a.kind==='日报'))
const latest=reports[0], content=$('#content')
const escapeHtml=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const date=r=>r.date.replaceAll('-','.')
const href=r=>'#read/'+r.id
const tags=['Megatron','SGLang','MoE','verl','Agentic RL','KV Cache']
const toText=html=>{const el=document.createElement('div');el.innerHTML=html;return el.textContent}
const texts=new Map()
function textOf(r){
 if(!texts.has(r))texts.set(r,[r.title,r.originalTitle,r.period,...r.sections.map(s=>s.title+' '+toText(s.html))].join('\n').toLowerCase())
 return texts.get(r)
}
const tagLink=t=>'<a class="tag" href="#graph/'+encodeURIComponent(t)+'">'+escapeHtml(t)+'</a>'
function terrain(){
 let lines='',dots=''
 const pts=[[87,194,0],[198,90,1],[288,170,2],[395,58,3],[523,123,4],[459,245,5]]
 const hill=(x,c,s)=>Math.exp(-((x-c)**2)/(2*s*s))
 for(let i=0;i<62;i++){
  const t=i/61
  let path=''
  for(let j=0;j<=210;j++){
   const x=j*3
   const y=162+110*t+(12*Math.sin(x/56+t*6)+6*Math.sin(x/24-i/12))
    -hill(x,197-t*64,43+t*45)*(71-25*t)
    -hill(x,395+42*t,54+29*t)*(118-19*t)*(.85+.15*Math.cos(i/6))
    -hill(x,532-t*110,28+30*t)*54*t
    +hill(x,294,62)*20*Math.sin(i/10)
   path+=(j?'L':'M')+x+','+y.toFixed(2)
  }
  lines+='<path d="'+path+'" opacity="'+(.26+.64*t).toFixed(2)+'"/>'
 }
 pts.forEach(([x,y,n])=>{
  const t=tags[n]
  dots+='<a href="#graph/'+encodeURIComponent(t)+'" aria-label="探索 '+t+'"><path d="M'+x+' '+y+'v-21"/><circle cx="'+x+'" cy="'+y+'" r="10" opacity=".15"/><circle class="bead" cx="'+x+'" cy="'+y+'" r="4.6"/><text x="'+x+'" y="'+(y-27)+'">'+t+'</text></a>'
 })
 return '<svg class="terrain" viewBox="0 0 630 290" role="group" aria-label="点击主题打开知识网络"><defs><linearGradient id="fade"><stop stop-color="white" stop-opacity="0"/><stop offset=".15" stop-color="white"/><stop offset=".82" stop-color="white"/><stop offset="1" stop-color="white" stop-opacity="0"/></linearGradient><mask id="edge"><rect width="630" height="290" fill="url(#fade)"/></mask><pattern id="grid" width="15" height="15" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".72" fill="currentColor" opacity=".34"/></pattern></defs><g mask="url(#edge)"><rect width="630" height="280" fill="url(#grid)"/><g stroke="currentColor" stroke-width=".83" fill="none">'+lines+'</g></g>'+dots+'</svg>'
}
const chosen=[
 ['训练框架','Megatron 的分布式训练栈走到迁移路口','Megatron'],
 ['推理系统','显存与并发，Rollout 还能省在哪里？','Agentic RL'],
 ['强化学习','权重同步正在成为独立的工程问题','verl'],
 ['智能体','评测分数上升，任务真的完成了吗？','本期重点']
]
function heading(small,big){return '<div class="over">'+small+'</div><h1>'+big+'<em>.</em></h1>'}
function reportGroup(r){
 const parts=grouped.get(r.id)
 if(!parts)return ''
 const links=parts.map(p=>'<a href="'+href(p)+'"><span>'+escapeHtml(directions[p.direction]).replace('AI Infra ','AI Infra <wbr>').replace('Agent-Lightning','<span class="unbroken">Agent-Lightning</span>')+'</span><b aria-hidden="true">↗</b></a>').join('')
 const pending=keys.filter(k=>!parts.some(p=>p.direction===k)).map(k=>directions[k])
 return '<div class="directions"><div class="sectionHead"><h2>分方向日报</h2><span>'+parts.length+' / '+keys.length+'</span></div><div class="directionLinks">'+links+'</div>'+
 (pending.length?'<p class="note">暂缺　'+pending.map(escapeHtml).join('、')+'</p>':'')+'</div>'
}
function home(){
 const picks=latest.sections.filter(s=>!s.lead&&s.title!=='正文'&&!s.title.startsWith('来源')).slice(0,4)
 const lead=latest.sections.find(s=>s.lead)
 const items=document.createElement('div')
 items.innerHTML=lead?.html||''
 const headlines=[...items.querySelectorAll('ol>li')].slice(0,4).map((li,i)=>['重点 '+(i+1),(li.querySelector('strong')||li).textContent.trim().slice(0,54),lead.title])
 const focus=headlines.length>=3?headlines:latest.period==='2026-W52'?chosen:(picks.length?picks:latest.sections.slice(0,1)).map(s=>[latest.kind,s.title==='正文'?toText(s.html).trim().slice(0,50):s.title,s.title])
 const used=new Set([latest.date])
 const past=[reports[1],reports.find(r=>r.kind==='月报'),reports.find(r=>r.kind==='日报'),...reports].filter(r=>{
  if(!r||used.has(r.date))return false
  used.add(r.date)
  return true
 }).slice(0,3)
 content.innerHTML='<section class="hero"><div>'+heading('DANER　/　TECH RADAR','技术雷达')+'<p>追踪大模型训练、推理和智能体的进展，<br>记录那些值得再看一眼的变化。<br>日报以运行当天（北京时间）为期号，统计截止见各期。</p></div>'+terrain()+'</section>'+
 '<section class="featured"><div class="feature"><div class="over"><i></i> 最新'+latest.kind+'　 /　 '+date(latest)+'</div><h2><a href="'+href(latest)+'">'+escapeHtml(latest.title)+'</a></h2><a class="action" href="'+href(latest)+'">'+(latest.waiting?'浏览本期分报':'阅读完整'+latest.kind)+'</a></div><div class="picks">'+(latest.waiting?'<p class="note">本期汇总待更新，已发布的分报可直接阅读。</p>':'')+focus.map(([t,title,section],i)=>{
 const ix=latest.sections.findIndex(s=>section==='本期重点'?s.lead:s.title.toLowerCase().includes(section.toLowerCase()))
 return '<a href="'+href(latest)+'/'+Math.max(ix,0)+'"><div><small>'+t+'</small><strong>'+escapeHtml(title)+'</strong></div></a>'
 }).join('')+'</div></section>'+reportGroup(latest)+
 '<div class="sectionHead"><h2>往期精选</h2><a href="#archive">全部 '+reports.length+' 期</a></div>'+list(past)
}
function list(items,topic='',q=''){
 return '<div class="list">'+items.map(r=>{
 const ix=topic?r.sections.findIndex(s=>!s.lead&&s.tags.includes(topic)):q?r.sections.findIndex(s=>toText(s.html).toLowerCase().includes(q)):-1
 const text=q?textOf(r):'',pos=text.indexOf(q)
 const snippet=q&&pos>=0?'<p class="snippet">'+escapeHtml(text.slice(Math.max(0,pos-24),pos))+'<mark>'+escapeHtml(q)+'</mark>'+escapeHtml(text.slice(pos+q.length,pos+q.length+58))+'…</p>':''
 return '<a href="'+href(r)+(ix>=0?'/'+ix:'')+'"><time>'+date(r)+'</time><span class="type">'+r.kind+'</span><div><strong>'+escapeHtml(r.title)+'</strong>'+(grouped.has(r.id)?'<span class="partCount">'+grouped.get(r.id).length+' 篇分报</span>':'')+snippet+'</div></a>'
 }).join('')+'</div>'
}
function archive(search){
 content.innerHTML='<section class="page">'+heading('ARCHIVE　/　'+reports.length+' ISSUES','往期归档')+'<input id="query" type="search" placeholder="搜索报告全文，如 MoE、显存、Rollout" aria-label="搜索报告全文"><div id="filters" class="tabs">'+['全部',...types].map((k,i)=>'<button aria-pressed="'+(!i)+'">'+k+'</button>').join('')+'</div><div id="result" aria-live="polite"></div></section>'
 let kind='全部'
 function update(){
  const q=$('#query').value.toLowerCase().trim()
  const found=(q?articles:reports).filter(r=>(kind==='全部'||kind===r.kind||kind==='日报'&&r.parent)&&(!q||textOf(r).includes(q)))
  $('#result').innerHTML='<p class="note">'+(found.length?'共 '+found.length+(q?' 篇　·　含分方向日报':' 期　·　按报告周期倒序'):'')+'</p>'+(found.length?list(found,'',q):'<div class="empty">'+(q?'没有找到匹配的报告，试试其他关键词。':'暂无有效'+kind+'，有完整内容后会在这里显示。')+'</div>')+(!q&&['全部','周报'].includes(kind)?'<p class="note">存档说明　2026 年第 43 周没有有效采集内容，未列入周报。</p>':'')
 }
 $('#query').oninput=update
 $('#filters').onclick=e=>{if(e.target.tagName!=='BUTTON')return;kind=e.target.textContent;document.querySelectorAll('.tabs button').forEach(b=>b.setAttribute('aria-pressed',b===e.target));update()}
 update()
 if(search)$('#query').focus()
}
function graph(t){
 if(!topics.includes(t))t='verl'
 const sections=articles.flatMap(r=>r.sections).filter(s=>!s.lead&&s.tags.includes(t))
 const peers=topics.filter(n=>n!==t).map(n=>[n,sections.filter(s=>s.tags.includes(n)).length]).filter(x=>x[1]).sort((a,b)=>b[1]-a[1]).slice(0,8)
 let lines='',nodes=''
 const positions=[[297,45],[458,84],[500,201],[449,308],[288,348],[125,304],[82,195],[120,80]]
 peers.forEach(([n,c],i)=>{
  const [x,y]=positions[i]
  lines+='<line x1="290" y1="196" x2="'+x+'" y2="'+y+'" stroke-width="'+(1+3*c/peers[0][1])+'"/>'
  nodes+='<a href="#graph/'+encodeURIComponent(n)+'"><rect x="'+(x-64)+'" y="'+(y-20)+'" width="128" height="40" rx="20"/><text x="'+x+'" y="'+(y+5)+'">'+n+' · '+c+'</text></a>'
 })
 const matched=articles.filter(r=>r.tags.includes(t))
 content.innerHTML='<section class="page">'+heading('DISCOVERY　/　'+topics.length+' TOPICS','知识网络')+'<p class="note">连线表示两个主题在同一技术章节中出现，数字是共同出现的章节数。点击节点切换主题。</p><div class="network"><svg viewBox="0 0 580 394">'+lines+nodes+'<circle cx="290" cy="196" r="60"/><text class="center" x="290" y="202">'+t+'</text></svg><div><h2>探索主题</h2>'+topics.map(n=>'<a class="tag '+(t===n?'active':'')+'" href="#graph/'+encodeURIComponent(n)+'">'+n+'</a>').join('')+'</div></div><div class="sectionHead"><h2>'+t+' 相关报告</h2>'+matched.length+' 篇</div>'+list(matched,t)+'</section>'
}
function article(id,section){
 const r=byId.get(id);if(!r)return home()
 document.title=r.title+' · daner.'
 const series=r.parent?articles.filter(p=>p.direction===r.direction):reports
 const index=series.indexOf(r)
 const parent=byId.get(r.parent)
 const back=parent?'<a class="back" href="'+href(parent)+'">← 返回 '+escapeHtml(parent.period)+(parent.waiting?' 分报目录':' 全方向汇总')+'</a>':''
 const source=r.waiting?'<p class="note">本期汇总待更新，以下分报可单独阅读。</p>':'<p class="note"><a rel="noopener" target="_blank" href="https://github.com/daneren/daneren.github.io/blob/main/'+r.source+'">查看 Markdown 原文</a>　·　AI 辅助整理，观点及指标请以原始发布为准。</p>'
 const lead=r.sections.find(s=>s.lead)
 const intro=lead?Array.from(new DOMParser().parseFromString(lead.html,'text/html').querySelectorAll('li strong:first-child, h3')).slice(0,6).map(el=>el.textContent.trim()).filter(t=>t.length>5):[]
 const guide=intro.length&&r.sections.indexOf(lead)>1?'<div class="guide"><strong>本期导读</strong><ul>'+intro.map(t=>'<li>'+escapeHtml(t)+'</li>').join('')+'</ul></div>':''
 content.innerHTML='<section class="reader"><aside><a href="#archive">往期归档</a><div class="over">本期目录</div>'+r.sections.map((s,i)=>'<a href="'+href(r)+'/'+i+'">'+escapeHtml(s.title)+'</a>').join('')+'</aside><article>'+back+'<div class="over">'+r.kind+'　 /　 '+(r.period===r.date?'':r.period+'　 /　 ')+date(r)+'</div><h1>'+escapeHtml(r.originalTitle).replace(/(\d{4}-\d\d-\d\d)$/,'<wbr><span class="titleDate">$1</span>')+'</h1>'+source+guide+reportGroup(r)+'<details><summary>本期目录</summary>'+r.sections.map((s,i)=>'<a href="'+href(r)+'/'+i+'">'+escapeHtml(s.title)+'</a>').join('')+'</details>'+r.sections.map((s,i)=>'<section id="part'+i+'" class="'+(s.lead?'lead':'')+'">'+(s.title==='正文'?'':'<h2>'+escapeHtml(s.title)+'</h2>')+s.html+'</section>').join('')+'<h2>继续探索</h2>'+r.tags.map(tagLink).join('')+'<div class="next">'+(series[index+1]?'<a href="'+href(series[index+1])+'">上一期</a>':'')+(back||'<a href="#archive">所有报告</a>')+(series[index-1]?'<a href="'+href(series[index-1])+'">下一期</a>':'')+'</div></article></section>'
 document.querySelectorAll('article table').forEach(table=>{
  const labels=[...table.querySelectorAll('thead th')].map(th=>th.textContent)
  table.querySelectorAll('tbody tr').forEach(tr=>[...tr.cells].forEach((td,i)=>td.dataset.label=labels[i]||''))
 })
 if(section&&$('#part'+section))$('#part'+section).scrollIntoView()
}
function render(){
 const [mode,value,part]=location.hash.slice(1).split('/')
 document.title='技术雷达 · daner.'
 scrollTo(0,0)
 const nav=mode==='read'||mode==='search'?'archive':mode||'home'
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+nav))
 if(mode==='archive'||mode==='search')archive(mode==='search')
 else if(mode==='graph')graph(decodeURIComponent(value||''))
 else if(mode==='read'&&(!part||/^\d+$/.test(part)))article(value,part)
 else home()
}
$('#search').onclick=()=>{if($('#query'))$('#query').focus();else location.hash='search'}
document.onkeydown=e=>{if(e.key==='/'&&!e.ctrlKey&&!e.metaKey&&document.activeElement!==$('#query')){e.preventDefault();$('#search').click()}}
$('#theme').onclick=()=>{document.body.classList.toggle('dark');try{localStorage.radarTheme=document.body.className}catch{}}
try{if(localStorage.radarTheme==='dark')document.body.className='dark'}catch{}
document.addEventListener('click',e=>{const a=e.target.closest('a');if(a?.hash==='#top'){e.preventDefault();scrollTo({top:0,behavior:'smooth'})}else if(a&&a.hash===location.hash&&location.hash.startsWith('#read/'))render()})
window.onhashchange=render
render()
