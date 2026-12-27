import {ridge,sum,mean,sd,corr,parse,sample,risk,simulate,analogs,backtest,anomalies,passages,search,topics} from './quant.mjs'
const $=id=>document.getElementById(id)
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const fmt=x=>x==null?'—':x.toFixed(3), pct=x=>(x*100).toFixed(2)+'%'
const card=(title,body)=>'<article><h2>'+title+'</h2>'+body+'</article>'
const grid=(...a)=>'<div class="grid">'+a.join('')+'</div>'
const metrics=a=>'<div class="metrics">'+a.map(([k,v])=>'<article>'+k+'<strong>'+v+'</strong></article>').join('')+'</div>'
const table=(keys,rows)=>'<div class="scroll"><table><thead><tr>'+keys.map(k=>'<th>'+esc(k)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
const select=(name,id,values,current)=>'<label>'+name+'<select id="'+id+'">'+values.map(v=>'<option '+(v==current?'selected':'')+'>'+esc(v)+'</option>').join('')+'</select></label>'
const view=$('view'),controls=$('controls')
const tabs=['Model intelligence','Stock screener','Pattern search','Portfolio risk','Document research']
let rows=[],page=0,ticker='TCS',h=1,w=20,data=parse(sample()),source='Synthetic demo',asset=0,cut=data.dates.length-1,weights=[],shocks=[],days=20
const full='H Adaptive multimodal'
const download=(name,text)=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([text],{type:'text/plain'}));a.download=name;a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),2000)
}
$('save').onclick=()=>download('FinSight.txt',['FinSight • '+tabs[page],...Array.from(document.querySelectorAll('select,input:not([type=file])'),x=>x.labels?.[0]?.firstChild.textContent+' '+x.value),view.innerText,'Historical research only.'].join('\n'))
function render(){
 $('title').textContent=tabs[page]
 document.querySelector('nav').innerHTML=tabs.map((t,i)=>'<button class="'+(i===page?'active':'')+'">'+t+'</button>').join('')
 document.querySelectorAll('nav button').forEach((b,i)=>b.onclick=()=>{page=i;render()})
 controls.innerHTML=''
 if(page===4)return documents()
 if(page>1)return prices()
 if(!rows.length){view.textContent='Historical results unavailable. Reload or use the local tools.';return}
 controls.innerHTML=(page===0?select('Company','stock',[...new Set(rows.map(r=>r.stock))],ticker):select('Market','market',['All','India','US']))+select('Lookback · sessions','window',[20,30,60],w)+select('Horizon · sessions','horizon',[1,3,5],h)
 if(page===0)controls.innerHTML+=select('Rank by','rank',['MAE','RMSE'])
 else controls.innerHTML+='<label>Filter by ticker, sector or rule<input id="filter" placeholder="e.g. beats baseline"></label>'
 const update=()=>{
 w=+$('window').value;h=+$('horizon').value
 if(page===0){ticker=$('stock').value;models(rows.find(r=>r.stock===ticker&&r.h===h&&r.window===w))}
 else screenStocks()
 }
 controls.querySelectorAll('select,input').forEach(e=>e.oninput=update);update()
}
function models(r){
 const key=$('rank').value,sorted=r.models.slice().sort((a,b)=>a[key]-b[key])
 const first=sorted[0],base=r.models.find(m=>m.model==='Persistence')
 const bars=sorted.slice(0,8).map(m=>'<div class="bar"><span>'+m.model+'</span><i style="width:'+100*m[key]/sorted.at(-1)[key]+'%"></i>'+fmt(m[key])+'</div>').join('')
 const evidence=base.delta_high<0?'The paired interval favors the adaptive model.':base.delta_low>0?'The paired interval favors persistence.':'The paired interval includes zero. There is no clear winner.'
 view.innerHTML=metrics([['Lowest '+key+' · pp',fmt(first[key])],['Adaptive MAE · pp',fmt(r[full])],['90% interval coverage',pct(r.coverage)],['Test observations',r.n]])+
 grid(card(r.company+' · top 8','<p>'+key+' in percentage points · shorter is better</p>'+bars),
 card('Research brief','<small>'+r.start+' → '+r.end+'</small><p>'+first.model+' recorded the lowest '+key+' among '+sorted.length+' methods for '+ticker+' with a '+w+'-session window and a '+h+'-session horizon.</p><h2>Adaptive vs. persistence</h2>MAE difference '+fmt(r[full]-r.Persistence)+' pp<p>95% paired interval ['+fmt(base.delta_low)+', '+fmt(base.delta_high)+']. '+evidence+'</p><p>Adding sentiment changed technical-model MAE by '+fmt(r['C Sentiment']-r['B Technical'])+' pp. This comparison is exploratory.</p><a href="results.json">Source data ↗</a>'))+
 card('All methods',table(['Method','MAE','RMSE','Direction','Δ MAE lower¹','Upper¹'],sorted.map(m=>[m.model,fmt(m.MAE),fmt(m.RMSE),m.direction==null?'—':pct(m.direction),fmt(m.delta_low),fmt(m.delta_high)]))+'<p>¹ Paired error interval for adaptive multimodal minus the listed method. Lower errors are better. Direction is omitted when unavailable.</p>')
}
function screenStocks(){
 const q=$('filter').value.toLowerCase().trim(),market=$('market').value
 let list=rows.filter(r=>r.h===h&&r.window===w&&(market==='All'||r.country===market)).filter(r=>q==='beats baseline'?r[full]<r.Persistence:q==='undercovered'?r.coverage<.9:[r.company,r.sector,r.stock].join(' ').toLowerCase().includes(q))
 list.sort((a,b)=>(a[full]-a.Persistence)-(b[full]-b.Persistence))
 view.innerHTML=card('Adaptive model · '+list.length+' matches','<p>Try “beats baseline” or “undercovered” (coverage below 90%). Ranked by MAE difference in percentage points. Test dates vary by issuer.</p>'+table(['Stock','Sector','End date','MAE','Δ vs baseline','Coverage','Width (pp)'],list.map(r=>[r.stock,r.sector,r.end,fmt(r[full]),fmt(r[full]-r.Persistence),pct(r.coverage),fmt(r.width)])))
}
function prices(){
 controls.innerHTML='<label>Adjusted close CSV<input type="file" accept=".csv" id="file"></label><button id="template">Sample CSV ↓</button><button id="demo">Reset demo</button>'+select('Through','cut',data.dates.slice(99),data.dates[cut])+(page===2?select('Series','asset',data.names,data.names[asset]):select('Simulated sessions','days',[5,20,60],days))
 $('template').onclick=()=>download('sample.csv',sample())
 function load(csv,name){data=parse(csv);source=name;cut=data.dates.length-1;asset=0;weights=[];shocks=[];render()}
 $('demo').onclick=()=>load(sample(),'Synthetic demo')
 $('file').onchange=async e=>{
 const f=e.target.files[0];if(!f)return
 try{if(f.size>3000000)throw Error('Maximum size is 3 MB.');load(await f.text(),'Imported · '+f.name)}
 catch(err){view.textContent=err.message+' Previous data retained.'}
 }
 controls.querySelectorAll('select').forEach(el=>el.onchange=()=>{
 cut=data.dates.indexOf($('cut').value)
 if(page===2)asset=data.names.indexOf($('asset').value);else days=+$('days').value
 render()
 })
 view.innerHTML='<p><span class="accent">'+esc(source)+'</span> · '+data.dates[0]+' to '+data.dates[cut]+' · Use Date (YYYY-MM-DD), then 1–12 aligned price columns in one currency. Minimum 100 rows.</p><div id="analysis"></div>'
 const series=data.returns.map(r=>r.slice(0,cut))
 if(page===2)patterns(series[asset]);else portfolio(series)
}
function plot(a){
 const hi=Math.max(...a),lo=Math.min(...a)
 const pts=a.map((v,i)=>[i*600/(a.length-1),150-(v-lo)*140/(hi-lo||1)].join(',')).join(' ')
 return '<svg class="chart" viewBox="0 0 600 165" role="img" aria-label="Indexed growth over the selected period"><path d="M0 10H600M0 80H600M0 150H600" stroke="#324849"/><polyline points="'+pts+'" fill="none" stroke="#bafb8b" stroke-width="2"/></svg><p>Growth of 1 · low '+fmt(lo)+' / high '+fmt(hi)+'</p>'
}
function patterns(r){
 const model=ridge(r,r.length),a=analogs(r,r.length),t=backtest(r).map(x=>({...x,linear:ridge(r,x.i).prediction})),z=anomalies(r),m=risk(r)
 $('analysis').innerHTML=metrics([['Mean next 5 · matches',pct(mean(a.map(x=>x.next)))],['30-row volatility¹',pct(sd(r.slice(-30))*Math.sqrt(252))],['Max drawdown',pct(m.dd)],['Outliers',z.length]])+
 grid(card(data.names[asset]+' · indexed history',plot([1,...m.path])+'<p>¹ Annualized assuming 252 sessions. Outliers exceed or meet 2.5 standard deviations against the previous 30 returns.</p>'),
 card('Nearest historical patterns',table(['End','Distance','Next 5'],a.map(x=>[data.dates[x.i],fmt(x.d),pct(x.next)]))+'<p>Up to five non-overlapping matches by RMS distance between standardized 10-session returns. Outcomes end before the query starts.</p>'))+
 grid(card('Ridge regression · next 5 rows','<h2 class="accent">'+pct(model.prediction)+'</h2><p>'+model.n+' historical examples. Each row below contributes to the fitted estimate. Effects describe the model only.</p>'+table(['Feature','Contribution'],[model.intercept,...model.contributions].map((x,i)=>[['Intercept','Last return','5-row mean','20-row mean','20-row volatility'][i],pct(x)]))),
 card('Volatility shift',table(['Period','Daily volatility'],[['Previous 60',pct(sd(r.slice(-90,-30)))],['Latest 30',pct(sd(r.slice(-30)))]] )+'<p>Change of '+((sd(r.slice(-30))-sd(r.slice(-90,-30)))*100).toFixed(3)+' percentage points. The two windows do not overlap.</p>'))+
 grid(card('Walk-forward check','<p>Five consecutive tests · nearest-neighbor MAE '+pct(mean(t.map(x=>Math.abs(x.prediction-x.actual))))+' vs ridge '+pct(mean(t.map(x=>Math.abs(x.linear-x.actual))))+' vs zero-return baseline '+pct(mean(t.map(x=>Math.abs(x.actual))))+'. Small exploratory sample.</p>'+table(['Origin','k','kNN','Ridge','Observed'],t.map(x=>[data.dates[x.i],x.k,pct(x.prediction),pct(x.linear),pct(x.actual)]))),
 card('Recent outliers',z.length?table(['Date','Return','Z score'],z.slice(0,8).map(x=>[data.dates[x.i+1],pct(x.v),fmt(x.z)])):'No flagged returns.'))
}
function portfolio(series){
 const names=data.names
 if(!weights.length){weights=names.map(()=>1);shocks=names.map(()=>-10)}
 $('analysis').innerHTML=card('Allocation & stress test','<p>Nonnegative relative weights are normalized. Returns assume daily rebalancing without costs. Shocks apply once to the current mix.</p>'+names.map((n,i)=>'<div class="tools"><label>'+n+' · weight<input type="number" min="0" max="1000000" id="w'+i+'" value="'+weights[i]+'"></label><label>Shock %<input type="number" min="-100" max="1000" id="s'+i+'" value="'+shocks[i]+'"></label><span id="share'+i+'"></span></div>').join('')+'<button id="equal">Equal weights</button> <button id="inv">Inverse volatility</button>')+'<br><div id="outputs"></div>'
 function run(){
 const out=$('outputs')
 if([...$('analysis').querySelectorAll('input')].some(x=>!x.value||!x.validity.valid)){out.textContent='Enter valid weights and shocks.';return}
 weights=names.map((_,i)=>+$('w'+i).value);shocks=names.map((_,i)=>+$('s'+i).value)
 const total=sum(weights)
 if(!total){out.textContent='Set at least one positive weight.';return}
 const ratios=weights.map((x,i)=>{const v=x/total;$('share'+i).textContent=pct(v)+' allocation';return v})
 const r=series[0].map((_,i)=>sum(series.map((a,j)=>ratios[j]*a[i])))
 const stats=risk(r),bounds=simulate(r,days)
 out.innerHTML=metrics([['Stress impact',pct(sum(shocks.map((x,i)=>x*ratios[i]/100)))],['Maximum drawdown',pct(stats.dd)],['95% daily VaR',pct(stats.loss)],['95% expected shortfall',pct(stats.es)]])+
 grid(card('Portfolio history',plot([1,...stats.path])+'<p>Annualized volatility '+pct(stats.vol)+' · Effective holdings '+(1/sum(ratios.map(x=>x*x))).toFixed(2)+' (inverse concentration).</p>'),
 card(days+'-session scenarios',table(['Percentile','Return'],bounds.map((x,i)=>[['5th','Median','95th'][i],pct(x)]))+'<p>2,000 seeded simulations resample individual historical returns independently. Serial dependence and unseen shocks are excluded. VaR and shortfall use the cutoff and mean loss of the worst 5% of historical rows, rounded up.</p>'))+
 card('Return correlations',table(['Series',...names],series.map((a,i)=>[names[i],...series.map(b=>fmt(corr(a,b)))])))
 }
 $('analysis').querySelectorAll('input').forEach(x=>{x.step='any';x.oninput=run})
 $('equal').onclick=()=>{weights=names.map(()=>1);portfolio(series)}
 $('inv').onclick=()=>{const vols=series.map(sd);if(vols.includes(0)){$('outputs').textContent='Inverse volatility requires all series to vary.';return}weights=vols.map(x=>Math.min(...vols)/x);portfolio(series)}
 run()
}
let current='',prior='',query='risk'
function documents(){
 controls.innerHTML='<button id="example">Load example</button><button id="clear">Clear documents</button>'
 view.innerHTML=grid(...['Current report or transcript','Prior report · optional'].map((label,i)=>card(label,'<input type="file" accept=".txt,.md" aria-label="'+label+'" id="file'+i+'"><textarea maxlength="150000" aria-label="Paste '+label+'" id="doc'+i+'" placeholder="Paste text or import TXT / Markdown">'+esc(i?prior:current)+'</textarea>')))+
 card('Search evidence','<p>Local BM25 passage ranking · 150,000 characters per document. Matches are excerpts, not verified answers. References count passages from the start of each file.</p><div class="tools"><input id="q" aria-label="Search terms" value="'+esc(query)+'"><button class="primary" id="ask">Find passages</button></div><div id="answer"></div>')
 $('example').onclick=()=>{current='Fictional sample. Revenue rose 8% in Q2. Supply risk increased as shipping costs rose. Management expects slower demand. Analyst: What is the inventory risk?';prior='Revenue rose 3% in Q1. Currency risk remained elevated.';query='risk';documents()}
 $('clear').onclick=()=>{current=prior='';documents()}
 for(let i=0;i<2;i++){
 const input=$('doc'+i)
 input.oninput=()=>{if(i)prior=input.value;else current=input.value;$('answer').textContent='Run search to refresh findings.'}
 $('file'+i).onchange=async e=>{
 const f=e.target.files[0];if(!f)return
 if(f.size>600000){$('answer').textContent='File too large.';return}
 const s=await f.text()
 if(s.length>150000){$('answer').textContent='Text exceeds 150,000 characters.';return}
 input.value=s;input.oninput();find()
 }
 }
 function find(){
 query=$('q').value
 const docs=[passages(current),passages(prior)]
 const results=docs.map((lines,i)=>{
 const hits=search(lines,query)
 return card(i?'Prior':'Current',hits.length?hits.map(h=>'<blockquote>['+(i?'P':'C')+(h.i+1)+'] '+esc(h.text)+'</blockquote>').join(''):'No matching passages.')
 })
 const risk=/\b(risks?|uncertain\w*|loss\w*|litigation|declin\w*|shortage\w*|debt|delays?)\b/i
 const old=new Set(docs[1].map(l=>l.toLowerCase()))
 const risks=docs[0].map((l,i)=>[i+1,l]).filter(([,l])=>risk.test(l)&&!old.has(l.toLowerCase()))
 const flags=(re)=>docs[0].flatMap((l,i)=>re.test(l)?['<blockquote>[C'+(i+1)+'] '+esc(l)+'</blockquote>']:[]).slice(0,6).join('')||'None found.'
 $('answer').innerHTML=grid(...results)+card('Key passages · current document',search(docs[0],topics(docs[0]).map(([w])=>w).join(' ')).slice(0,3).map(h=>'<blockquote>[C'+(h.i+1)+'] '+esc(h.text)+'</blockquote>').join('')||'No key passages.')+'<p>Frequent terms · '+esc(topics(docs[0]).map(([k,v])=>k+' ×'+v).join(' · '))+'</p>'+
 card('Risk mentions'+(prior?' absent verbatim from prior text':''),'<p>Keyword matches · wording changes may describe the same risk.</p>'+ (risks.slice(0,8).map(([i,l])=>'<blockquote>[C'+i+'] '+esc(l)+'</blockquote>').join('')||'None found.'))+
 grid(card('Guidance mentions',flags(/\b(expect\w*|outlook|guidance|forecast\w*|anticipat\w*)\b/i)),card('Figures in context',flags(/\d/)))+
 card('Transcript questions',flags(/\?/))
 }
 $('ask').onclick=find;$('q').onkeydown=e=>{if(e.key==='Enter')find()};find()
}
try{rows=await (await fetch('./results.json')).json()}catch{}
render()
