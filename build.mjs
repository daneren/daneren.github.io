import { readFileSync as read, readdirSync, mkdirSync, writeFileSync, existsSync, lstatSync, renameSync } from 'node:fs'
import { join } from 'node:path'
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
const types={daily_summary:'日报',weekly:'周报',monthly:'月报',quarterly:'季报',semiannual:'半年报',annual:'年报'}
const plain=s=>s.replace(/[*_#\x60]/g,'').replace(/\[([^\]]+)\]\([^)]+\)/g,'$1').trim()
function dated(s){
 const [y,n]=s.split('-')
 if(n.startsWith('W')){
  const d=new Date(Date.UTC(+y,0,4))
  d.setUTCDate(4-(d.getUTCDay()+6)%7+7*(Number(n.slice(1))-1)+4)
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
  if(entry.isDirectory()&&recurse&&/^\d{4}(?:-\d\d)?$/.test(entry.name))inputs(join(folder,entry.name),true)
  if(entry.isFile()&&entry.name.endsWith('.md'))archives.set(entry.name,join(folder,entry.name))
 }
}
inputs(root,true)
if(!process.env.RADAR_REPORTS)inputs('.staging',false)
for(const [file,path] of [...archives.entries()].sort()){
 const m=/^(daily_summary|weekly|monthly|quarterly|semiannual|annual)_(\d{4}(?:-(?:\d\d(?:-\d\d)?|W\d\d|Q[1-4]|H[12]))?)\.md$/.exec(file)
 if(!m)continue
 const [,kind,period]=m
 if(lstatSync(path).isSymbolicLink())throw Error('Refusing linked input')
 const raw=read(path,'utf8').replaceAll('\r','')
 const incoming=path.startsWith('.staging/')
 if(incoming&&(!/^<!-- radar-public -->\n/.test(raw)||!/^## (?:本期重点|今日全局要点)/m.test(raw)||!/^## 来源/m.test(raw)||!raw.includes('https://')))throw Error('新报告缺少公开标记、重点或来源 '+file)
 if(incoming&&(blocked.test(raw)||/https?:\/\/(?:localhost|127\.|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)|内部资料|公司机密|禁止外传|密钥|钉钉群|收件人|gh[pousr]_|github_pat_|AKIA[A-Z0-9]{16}|!\[.*?\]\(|<(?:script|iframe|img|object|embed)\b/i.test(raw)))throw Error('新报告需复查公开范围 '+file)
 if(/8 个方向的源文件全部缺失|已聚合日报[^：\n]*：0 份|去重后有效.*?：0 条/.test(raw))continue
 const parts=raw.split(/^## /m)
 const sections=[]
 for(const part of parts.slice(1)){
  const [head,...lines]=part.split('\n')
  if(/子报告清单|跟踪列表|任务变更|数据链路告警/.test(head))continue
  const body=lines.map(l=>l.replace('内部镜像同步可搭便车。','').replace('若内部仍基于','若仍基于').replace('内部评审模板','评审模板').replace('盘点内部是否','盘点是否').replace('对内部 fork','对既有 fork').replace('子报告详见附件。','')).filter(l=>!(/^(?:📄|.*daily_reports\/|.*\.md[）\x60]|.*tracking_list\.json|.*(?:执行命令|定时任务|收件人|邮件投递))/.test(l)||blocked.test(l))).join('\n').trim().replace(/---\s*$/,'').trim()
  if(!body||blocked.test(head))continue
  const title=plain(head).replace(/^[一二三四五六七八九十\d]+[.、．]\s*/,'').replace(/[📄⚠️🌐]/gu,'').trim()
  const lead=/全局要点|最重要|范式级变化|本期重点/.test(head)
  const html=String(markdown.processSync(body))
  const tags=topics.filter((t,i)=>terms[i].test(body))
  sections.push({title:lead?'本期重点':title,lead,html,tags,body})
 }
 sections.sort((a,b)=>Number(b.lead)-Number(a.lead))
 if(!sections.length)continue
 const id=kind+'-'+period
 const dates=dated(period)
 const title=(period.startsWith('2026-')&&labels[period.slice(5)])||plain(parts[0].split('\n').find(s=>s.startsWith('# '))||period)
 if(blocked.test(title)||!sections.some(s=>s.lead))throw Error('报告缺少导读或标题不适合公开 '+file)
 const doc='# '+title+'\n\n> '+types[kind]+' · '+period+' · AI 辅助整理，技术细节以原始发布为准。\n\n'+sections.map(s=>'## '+s.title+'\n\n'+s.body).join('\n\n')+'\n'
 const out=join('reports',dates.slice(0,4),dates.slice(0,7),file)
 if(incoming||process.env.RADAR_REPORTS)save(out,doc)
 for(const s of sections)delete s.body
 const tags=topics.filter(t=>sections.some(s=>s.tags.includes(t)))
 reports.push({id,title,period,kind:types[kind],date:dates,sections,tags})
}
reports.sort((a,b)=>b.date.localeCompare(a.date))
if(!reports.length)throw Error('没有可展示的技术报告')
const counts=topics.map(name=>reports.filter(d=>d.tags.includes(name)).length)
const data=JSON.stringify({reports,topics,counts,types:Object.values(types)}).replaceAll('<','\\u003c')
const source=read('index.html','utf8').replace('/*SITE_CSS*/',()=>read('style.css','utf8')).replace('/*SITE_DATA*/',()=>data).replace('/*SITE_JS*/',()=>read('app.js','utf8'))
save('docs/index.html',source)
if(existsSync('public-blog/.openai/hosting.json'))save('public-blog/dist/index.html',source)
console.log('Built',reports.length,'summaries.',reports.map(d=>d.period).join(' '))
