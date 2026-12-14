import {test} from 'node:test';
import assert from 'node:assert/strict';
import {summarize,decide} from '../autoscaler/policy.js';
const c={upMs:400,downMs:150,windowSeconds:10,upHoldMs:10000,downHoldMs:30000,cooldownMs:30000,minSamples:20};
const state=()=>({highSince:null,lowSince:null,lastChange:0});
const input=(mean,delta,count=2)=>({stats:{mean_ms:mean,delta_ms:delta},activeCount:count,enabled:true,healthy:true});
test('four independent intervention combinations are possible',()=>{
  const route=p=>p>=300; // same condition as Lua, reference-level test
  for (const [p,mean,expected] of [[100,200,'false/hold'],[450,200,'true/hold'],[200,500,'false/up'],[650,500,'true/up']]) {
    const s=state();decide(c,s,input(mean,0),40000);
    const a=decide(c,s,input(mean,0),50000).action;
    assert.equal(`${route(p)}/${a}`,expected);
  }
});
test('scale-up needs persistence, respects cooldown and max capacity',()=>{
  const s=state();assert.equal(decide(c,s,input(500,10),40000).action,'hold');
  assert.equal(decide(c,s,input(500,10),49999).action,'hold');
  assert.equal(decide(c,s,input(500,10),50000).action,'up');
  assert.equal(decide(c,s,input(500,10,5),50000).reason,'maximum_capacity');
  s.lastChange=49000;assert.equal(decide(c,s,input(500,10),50000).reason,'cooldown');
});
test('scale-down needs persistence and respects base floor',()=>{
  const s=state();decide(c,s,input(100,-10,3),40000);
  assert.equal(decide(c,s,input(100,-10,3),69999).action,'hold');
  assert.equal(decide(c,s,input(100,-10,3),70000).action,'down');
  assert.equal(decide(c,s,input(100,-10,2),70000).reason,'minimum_capacity');
});
test('missing predictions, disabled scaling, and failed health reset persistence',()=>{
  for (const x of [{stats:null},{enabled:false},{healthy:false}]) {
    const s=state();decide(c,s,input(500,0),40000);
    assert.equal(decide(c,s,{...input(500,0),...x},60000).action,'hold');assert.equal(s.highSince,null);
  }
});
test('window requires coverage, freshness and sample count',()=>{
  const w={now_second:11,buckets:Array.from({length:10},(_,i)=>({second:i+1,count:5,mean_ms:100+i*10}))};
  const v=summarize(w,c);assert.equal(v.samples,50);assert.equal(v.mean_ms,145);assert.equal(v.delta_ms,50);
  assert.equal(summarize({...w,now_second:30},c),null);
  assert.equal(summarize({...w,buckets:w.buckets.slice(0,3)},c),null);
});
test('high but falling prediction does not add capacity',()=>{
  const s=state();decide(c,s,input(500,-50),40000);
  assert.equal(decide(c,s,input(500,-50),60000).action,'hold');
});
