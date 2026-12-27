import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {corr,parse,sample,risk,simulate,analogs,backtest,anomalies,passages,search} from './docs/quant.mjs'
const csv=sample(),r=parse(csv).returns[0]
test('reject missing or invalid rows',()=>{
 for(const s of [csv.replace('2024-01-02','2024-01-01'),csv.replace('2024-01-02','2024-02-31'),csv.replace('BETA','ALPHA'),csv.replace(/\n[^,]+,[^,]+/,'\n2024-01-01,-3')])assert.throws(()=>parse(s))
})
test('daily historical risk and correlation',()=>{
 const a=risk([.1,-.2,...Array(18).fill(0)])
 assert.ok(Math.abs(a.dd+.2)<1e-9)
 assert.equal(a.es,.2);assert.equal(a.loss,.2)
 assert.equal(corr([1,1],[2,3]),null)
 assert.ok(Math.abs(corr(r,r)-1)<1e-8)
 assert.deepEqual(simulate([0],20),[0,0,0])
 assert.deepEqual(simulate(r,20),simulate(r,20))
 assert.ok(anomalies(r).some(x=>x.i===324))
})
test('walk forward uses only past observations',()=>{
 for(const {i,prediction} of backtest(r)){
 const matches=analogs([...r.slice(0,i),99],i)
 assert.ok(matches.every(x=>x.i+5<=i-10))
 assert.equal(matches.reduce((s,x)=>s+x.next,0)/matches.length,prediction)
 }
})
test('retrieval points to source and abstains on missing terms',()=>{
 const d=passages('Debt fell. Sales rose. Market share grew.')
 assert.equal(search(d,'sales')[0].i,1)
 assert.deepEqual(search(d,'tax'),[])
})
test('published model comparisons',()=>{
 const rows=JSON.parse(readFileSync('docs/results.json'))
 assert.equal(rows.length,99)
 for(const row of rows){
 assert.equal(row.models.length,21)
 assert.ok(row.models.some(m=>m.model==='Persistence'&&m.MAE===row.Persistence))
 }
})
import {ridge,sum} from './docs/quant.mjs'
test('ridge decomposition and cutoff',()=>{
 const m=ridge(r,100)
 assert.deepEqual(m,ridge(r.slice(0,100),100))
 assert.equal(m.prediction,m.intercept+sum(m.contributions))
 assert.equal(ridge(Array(110).fill(0),100).prediction,0)
})
