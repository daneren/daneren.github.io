import { readFileSync as read, readdirSync, mkdirSync, writeFileSync, existsSync, lstatSync, renameSync } from 'node:fs'
import { join } from 'node:path'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { unified } from 'unified'
import parse from 'remark-parse'
import gfm from 'remark-gfm'
import rehype from 'remark-rehype'
import stringify from 'rehype-stringify'

const root = process.env.RADAR_REPORTS || 'reports'
function save(file, data){
 mkdirSync(join(file,'..'),{recursive:true})
 if(existsSync(file)&&read(file,'utf8')===data)return
 writeFileSync(file+'.tmp',data,{flag:'w'})
 renameSync(file+'.tmp',file)
}
const markdown = unified().use(parse).use(gfm).use(rehype).use(stringify)
const labels = {
 '08-24':'SGLang 与 Agent Lightning 的版本演进',
 '08-26':'多模态 Agent 训练，数据如何流转',
 '08-27':'推理引擎与长上下文的交汇',
 '08-28':'从 vLLM 到 Agent Skills 的开源动向',
 'W41':'压缩 KV 缓存，推理引擎的共同选择',
 'W44':'训练没有报错，结果就一定可靠吗？',
 'W45':'CUDA 13 与训练软件栈的迁移窗口',
 'W46':'重新审视强化学习训练中的一致性',
 'W47':'从单次调用价格到任务完成成本',
 'W48':'重看 Megatron 的并行抽象',
 'W49':'低精度强化学习，误差如何度量？',
 'W50':'模型发布之外，推理引擎如何选型',
 'W51':'从模型适配到异构训练',
 'W52':'权重同步、显存与训练的隐性误差',
 '10':'从模型能力到工具与反馈设计',
 '11':'多模型分工与 Token 效率'
}
const topics=['Megatron','SGLang','vLLM','Agentic RL','MoE','verl','推理','DeepSeek','强化学习','CUDA','KV Cache','NCCL','FP8','DeepSpeed','Triton','MTP','GRPO','RLVR','Qwen','OpenRLHF','FSDP','AReaL','Rollout','量化']
const terms=topics.map((n)=>new RegExp(n==='KV Cache'?'KV(?:[ -]?Cache| 缓存| 池)':n==='Agentic RL'?'Agentic[ -]RL':n,'i'))
const directions={
 megatron:'Megatron',ai_infra_inference:'AI Infra 推理引擎',ai_infra_training:'AI Infra 训练基础设施',
 github_trending:'GitHub 热门',llm_cn:'国内大模型',llm_intl:'国际大模型',verl:'verl',agentic_rl:'Agentic RL + Agent-Lightning'
}
const types={daily_summary:'日报',weekly:'周报',semimonthly:'半月报',monthly:'月报',quarterly:'季报',semiannual:'半年报',annual:'年报'}
const plain=s=>s.replace(/[*_#\x60]/g,'').replace(/\[([^\]]+)\]\([^)]+\)/g,'$1').trim()
function dated(s){
 const [y,n='12',half]=s.split('-')
 if(half==='A')return y+'-'+n+'-15'
 if(half==='B')return new Date(Date.UTC(+y,+n,0)).toISOString().slice(0,10)
 if(n.startsWith('W')){
  const d=new Date(Date.UTC(+y,0,4))
  d.setUTCDate(4-(d.getUTCDay()+6)%7+7*(Number(n.slice(1))-1)+(s<='2026-W52'?4:6))
  return d.toISOString().slice(0,10)
 }
 if(s.length===10)return s
 const m=n?.startsWith('H')?+n[1]*6:n?.startsWith('Q')?+n[1]*3:Number(n||12)
 return new Date(Date.UTC(+y,m,0)).toISOString().slice(0,10)
}
const reports=[]
const blocked=/[\w.+-]+@[\w.-]+\.\w{2,}|\/Users\/|(?:api_key|password|webhook|access_token)\s*[=:]|alibaba-inc\.com|dingtalk\.com|(?:^|\D)1[3-9]\d{9}(?:\D|$)/i
const archives=new Map()
function inputs(folder,recurse){
 if(!existsSync(folder))return
 for(const entry of readdirSync(folder,{withFileTypes:true})){
  if(entry.isDirectory()&&recurse&&!entry.name.startsWith('.'))inputs(join(folder,entry.name),true)
  if(entry.isFile()&&entry.name.endsWith('.md')&&!entry.name.startsWith('.')&&entry.name!=='README.md'){
   if(archives.has(entry.name)&&!folder.startsWith('.staging'))throw Error('重复文件名 '+entry.name)
   archives.set(entry.name,join(folder,entry.name))
  }
 }
}
inputs(root,true)
if(!process.env.RADAR_REPORTS&&process.env.RADAR_SKIP_STAGING!=='1')inputs('.staging',false)
for(const [file,path] of [...archives.entries()].sort()){
 const part=file.match(/^([a-z_]+)_(\d{4}-\d\d-\d\d)\.md$/)
 const sub=part&&Object.hasOwn(directions,part[1])?part:null
 const m=sub||/^(daily_summary|weekly|semimonthly|monthly|quarterly|semiannual|annual)_(\d{4}(?:-(?:\d\d(?:-\d\d|-[AB])?|W\d\d|Q[1-4]|H[12]))?)\.md$/.exec(file)
 if(m&&((m[1]==='semimonthly')!==/-[AB]$/.test(m[2])))throw Error('无效半月报文件名 '+file)
 if(!m&&(process.env.RADAR_REPORTS||path.startsWith('.staging')))continue
 let day
 if(!m){
  day=file.match(/\d{4}-\d\d-\d\d/)?.[0]
  if(!day)day=execFileSync('git',['log','-1','--format=%cs','--',path],{encoding:'utf8'}).trim()||new Date().toISOString().slice(0,10)
 }
 const [,kind,period]=m||['','daily_summary',day]
 if(lstatSync(path).isSymbolicLink())throw Error('Refusing linked input')
 const original=read(path,'utf8')
 const raw=original.replaceAll('\r','')
 const incoming=path.startsWith('.staging/')
 if(/(?:api_key|password|access_token)\s*[=:]\s*["']?[A-Za-z0-9_./+~-]{14,}|gh[pousr]_[a-z0-9]{26,}|github_pat_[a-z0-9_]{40,}|AKIA[A-Z0-9]{16}|-----BEGIN [\w ]*PRIVATE KEY-----/i.test(raw))throw Error('检测到凭据格式，请在本地核查 '+file)
 if(blocked.test(raw)||/内部资料|禁止外传|密钥|收件人/i.test(raw))console.warn('::warning::请复核 '+file+' 的公开内容。未删改正文。')
 if(!raw.trim())throw Error('空文件 '+file)
 const tree=markdown.parse(raw)
 const heading=tree.children.find(n=>n.type==='heading'&&n.depth===1)
 const title=heading?raw.slice(heading.position.start.offset,heading.position.end.offset).replace(/^#\s+/,''):file.slice(0,-3)
 const groups=[]
 for(const node of tree.children){
  if(node===heading)continue
  if(node.type==='heading'&&node.depth===2){
   groups.push({title:raw.slice(node.position.start.offset,node.position.end.offset).replace(/^##\s+/,''),nodes:[]})
  }else{
   if(!groups.length)groups.push({title:'正文',nodes:[]})
   groups.at(-1).nodes.push(node)
  }
 }
 const sections=groups.map(({title,nodes})=>{
  const md={type:'root',children:nodes}
  const html=markdown.stringify(markdown.runSync(md))
  const tags=topics.filter((t,i)=>terms[i].test(title+' '+html))
  return {title,lead:/全局要点|最重要|范式级变化|本期重点/.test(title),html,tags}
 })
 if(!sections.length)throw Error('空报告 '+file)
 const id=kind+'-'+period+(m?'':'-'+createHash('sha256').update(file).digest('hex').slice(0,10))
 const dates=dated(period)
 const out=incoming||process.env.RADAR_REPORTS?join('reports',dates.slice(0,4),dates.slice(0,7),file):path
 if(incoming||process.env.RADAR_REPORTS){
  if(existsSync(out)&&read(out,'utf8')!==original)throw Error('与存档同名且内容不同，请人工核对 '+file)
  save(out,original)
 }
 const caption=sub?directions[kind]+'日报 · '+period:(m&&period.startsWith('2026-')&&labels[period.slice(5)])||title
 const digest=createHash('sha256').update(original).digest('hex')
 const tags=topics.filter(t=>sections.some(s=>s.tags.includes(t)))
 reports.push({id,title:caption,originalTitle:title,source:out.split('/').map(encodeURIComponent).join('/'),digest,period,kind:sub?'分报':types[kind],date:dates,sections,tags,...(sub?{direction:kind,parent:'daily_summary-'+period}:{} )})
}
reports.sort((a,b)=>b.date.localeCompare(a.date))
if(!reports.length)throw Error('没有可展示的技术报告')
const counts=topics.map(name=>reports.filter(d=>d.tags.includes(name)).length)
const data=JSON.stringify({reports,topics,counts,types:Object.values(types),directions}).replaceAll('<','\\u003c')
const source=read('index.html','utf8').replace('/*SITE_CSS*/',()=>read('style.css','utf8')).replace('/*SITE_DATA*/',()=>data).replace('/*SITE_JS*/',()=>read('app.js','utf8'))
save('docs/index.html',source)
if(existsSync('public-blog/.openai/hosting.json'))save('public-blog/dist/index.html',source)
console.log('Built',reports.length,'reports.',reports.map(d=>d.period).join(' '))
