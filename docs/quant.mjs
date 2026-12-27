export const sum=a=>a.reduce((s,x)=>s+x,0), mean=a=>sum(a)/a.length
export const sd=a=>{const m=mean(a);return Math.sqrt(mean(a.map(x=>(x-m)**2)))}
const dot=(a,b)=>sum(a.map((x,i)=>x*b[i]))
const norm=a=>{const m=mean(a),s=sd(a)||1;return a.map(x=>(x-m)/s)}
export const corr=(a,b)=>sd(a)&&sd(b)?dot(norm(a),norm(b))/a.length:null
export function parse(csv){
 const [header,...lines]=csv.trim().split(/\r?\n/).map(l=>l.split(',').map(v=>v.trim()))
 const names=header.slice(1)
 if(!/^date$/i.test(header[0])||!names.length||names.length>12||new Set(names).size!==names.length||names.some(n=>!/^\w[\w.-]{0,19}$/.test(n)))throw Error('Use Date followed by 1–12 distinct ticker names.')
 if(lines.length<100||lines.length>10000)throw Error('Provide 100–10,000 aligned price rows.')
 lines.forEach(([d,...v],i)=>{
 if(!/^\d{4}-\d\d-\d\d$/.test(d)||!Number.isFinite(Date.parse(d))||new Date(d).toISOString().slice(0,10)!==d||(i&&d<=lines[i-1][0])||v.length!==names.length||v.some(x=>!(+x>0&&+x<1e12&&+x>=1e-8)))throw Error('Check date order, ticker count and positive prices on line '+(i+2))
 })
 return {names,dates:lines.map(l=>l[0]),returns:names.map((_,j)=>lines.slice(1).map((l,i)=>l[j+1]/lines[i][j+1]-1))}
}
export function sample(){
 let seed=123,rand=()=>((seed=seed*16807%2147483647)/2147483647-.5)
 let p=[100,100,100],out=['Date,ALPHA,BETA,GAMMA']
 for(let i=0;i<360;i++){
 const market=rand()*.032
 p=p.map((v,j)=>v*(1+.0004+market*[1,.6,-.25][j]+rand()*.02-(i===325&&j===0?.085:0)))
 out.push([new Date(Date.UTC(2024,0,i+1)).toISOString().slice(0,10),...p.map(x=>x.toFixed(4))].join(','))
 }
 return out.join('\n')
}
export function risk(r){
 let level=1,peak=1,dd=0
 const path=r.map(x=>{level*=1+x;peak=Math.max(peak,level);dd=Math.min(dd,level/peak-1);return level})
 const tail=r.slice().sort((a,b)=>a-b).slice(0,Math.ceil(.05*r.length))
 return {path,dd,vol:sd(r)*Math.sqrt(252),loss:-tail.at(-1),es:-mean(tail)}
}
export function simulate(r,h){
 let seed=42
 const paths=Array.from({length:2000},()=>{
 let x=1
 for(let i=0;i<h;i++)x*=1+r[Math.floor((seed=seed*16807%2147483647)/2147483647*r.length)]
 return x-1
 }).sort((a,b)=>a-b)
 return [paths[99],paths[999],paths[1899]]
}
// Walk-forward nearest neighbours on trailing returns. No candidate outcome overlaps the query.
export function analogs(r,end,w=10){
 const target=norm(r.slice(end-w,end)),all=[]
 for(let i=w;i+5<=end-w;i++){
 const x=norm(r.slice(i-w,i))
 all.push({i,d:Math.sqrt(mean(x.map((v,j)=>(v-target[j])**2))),next:r.slice(i,i+5).reduce((p,v)=>p*(1+v),1)-1})
 }
 const picked=[]
 for(const a of all.sort((a,b)=>a.d-b.d)){
 if(picked.every(b=>Math.abs(b.i-a.i)>=w+5))picked.push(a)
 if(picked.length===5)break
 }
 return picked
}
export function backtest(r){
 const tests=[]
 for(let i=r.length-25;i+5<=r.length;i+=5){
 const actual=r.slice(i,i+5).reduce((p,x)=>p*(1+x),1)-1
 const matches=analogs(r,i),prediction=mean(matches.map(a=>a.next))
 tests.push({i,actual,prediction,k:matches.length})
 }
 return tests
}
export function anomalies(r){
 return r.flatMap((v,i)=>{
 if(i<30)return []
 const prior=r.slice(i-30,i),z=(v-mean(prior))/(sd(prior)||1e-10)
 return Math.abs(z)>=2.5?[{i,v,z}]:[]
 }).reverse()
}
const tokens=s=>(s.toLowerCase().match(/[\p{L}\d]+/gu)||[]).filter(w=>w.length>1&&!/^(what|where|are|the|in|of|to|and|for|how|did|was|is|on|with|does|this|about|from|were|that)$/.test(w))
export function passages(s){
 return s.split(/\n+|(?<=[.!?])\s+/).map(x=>x.trim()).filter(Boolean).flatMap(x=>x.match(/[\s\S]{1,750}/g))
}
export function search(lines,q){
 const terms=[...new Set(tokens(q))].slice(0,24)
 const docs=lines.map(tokens),avg=mean(docs.map(x=>x.length))||1
 const weights=terms.map(t=>Math.log((docs.length+1)/(docs.filter(d=>d.includes(t)).length+.5)))
 return docs.map((d,i)=>({i,text:lines[i],score:sum(terms.map((t,j)=>{
 const f=d.filter(x=>x===t).length
 return weights[j]*f*2.2/(f+1.2*(.25+.75*d.length/avg))
 }))})).filter(x=>x.score>0).sort((a,b)=>b.score-a.score).slice(0,5)
}
export function topics(lines){
 const counts=new Map()
 for(const w of tokens(lines.join(' ')))if(w.length>3)counts.set(w,(counts.get(w)||0)+1)
 return [...counts].sort((a,b)=>b[1]-a[1]).slice(0,10)
}
// Regularized linear regression via coordinate descent. Each target is
// fully observed at the cutoff. Standardization is fitted to training rows.
export function ridge(r,end){
 const features=i=>{
 const recent=r.slice(i-20,i)
 return [recent.at(-1),mean(recent.slice(-5)),mean(recent),sd(recent)]
 }
 const x=[],y=[]
 for(let i=20;i+5<=end;i++){
 x.push(features(i))
 y.push(r.slice(i,i+5).reduce((p,v)=>p*(1+v),1)-1)
 }
 const query=features(end),intercept=mean(y),residual=y.map(v=>v-intercept)
 const cols=query.map((_,j)=>x.map(row=>row[j]))
 const standardized=cols.map(norm),beta=query.map(()=>0)
 for(let pass=0;pass<30;pass++){
 standardized.forEach((col,j)=>{
 const prev=beta[j],len=dot(col,col)
 beta[j]=(dot(col,residual)+prev*len)/(len+x.length*.15)
 for(let i=0;i<x.length;i++)residual[i]-=(beta[j]-prev)*col[i]
 })
 }
 const contributions=cols.map((c,j)=>sd(c)?beta[j]*(query[j]-mean(c))/sd(c):0)
 return {prediction:intercept+sum(contributions),intercept,contributions,n:y.length}
}
