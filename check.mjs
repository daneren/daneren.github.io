import { readFileSync, readdirSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { Script } from 'node:vm'
import assert from 'node:assert/strict'
const page=readFileSync('docs/index.html','utf8')
const {reports}=JSON.parse(page.split('id="source">')[1].split('</script>')[0])
assert(reports.length>0)
assert.equal(new Set(reports.map(r=>r.id)).size,reports.length)
assert.deepEqual(readdirSync('docs').sort(),['.nojekyll','index.html'])
new Script(page.split('<script>')[1].split('</script>')[0])
for(const [i,r] of reports.entries()){
 const file=decodeURIComponent(r.source)
 assert(file.startsWith('reports/')&&!file.includes('..'))
 const raw=readFileSync(file)
 assert.equal(createHash('sha256').update(raw).digest('hex'),r.digest)
 assert(r.sections.length>0&&r.originalTitle)
 if(i)assert(reports[i-1].date>=r.date)
 const heads=raw.toString().split(/\r?\n/).filter(l=>l.startsWith('## ')).map(l=>l.slice(3))
 for(const title of heads)assert(r.sections.some(s=>s.title.trim()===title.trim()),file+' 缺少章节 '+title)
}
console.log(reports.length+' 期报告通过文件、标题、日期和章节校验')
