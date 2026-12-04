/** Public JS entry/lifecycle regression tests with explicit ORT/download sentinels. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createEfficientAT,outputSemantics,ARTIFACTS} from '../index.js';
import {createFrontend} from '../frontend.js';

const encoder=new TextEncoder();
const bytes={model:new Uint8Array([1,2,3]),frontend:encoder.encode(JSON.stringify({sample_rate:32000,n_fft:1024,hop:320,window:Array(800).fill(1),mel:Array.from({length:128},()=>[[1,1]])})),
  labels:encoder.encode(JSON.stringify(Array.from({length:527},(_,i)=>`label${i}`))),mids:encoder.encode(JSON.stringify(Array.from({length:527},(_,i)=>`/mid/${i}`)))};
const artifacts=Object.fromEntries(Object.entries(bytes).map(([key,value])=>[key,{url:`https://example.test/${key}`,sha256:createHash('sha256').update(value).digest('hex')}]));
function fixture({badHash=false,wrongNames=false,badOutput=false,failLoad=false,runPromise=null}={}){
  const calls={fetch:0,create:0,run:0,release:0,dispose:0,frames:[]};
  class Tensor{constructor(type,data,dims){Object.assign(this,{type,data,dims});}dispose(){calls.dispose++;}}
  const ort={Tensor,InferenceSession:{async create(){calls.create++;if(failLoad&&calls.create===1)throw Error('load failed');return {
    inputNames:wrongNames?['audio']:['mel'],outputNames:['scores','embedding'],
    async run({mel}){calls.run++;calls.frames.push(mel.dims[2]);if(runPromise)await runPromise;
      return {scores:new Tensor('float32',new Float32Array(badOutput?526:527).fill(.25),[1,badOutput?526:527]),embedding:new Tensor('float32',new Float32Array(384).fill(1),[1,384])};},
    async release(){calls.release++;},
  };}}};
  const fetch=async url=>{calls.fetch++;const key=url.split('/').at(-1),value=badHash&&key==='model'?new Uint8Array([99]):bytes[key];return new Response(value);};
  return {calls,ort,fetch,entry:createEfficientAT({ort,artifacts,fetch})};
}
const pcm=()=>new Float32Array(8000).fill(.05);

test('semantics discovery needs no model or download',()=>{const s=outputSemantics();assert.equal(s.sampleRate,32000);assert.equal(s.timestamps,'not produced');assert.match(s.scores,/independent/);});
test('default HF assets share a fixed immutable revision and complete hashes',()=>{
  const revisions=new Set();assert.equal(Object.keys(ARTIFACTS).length,4);
  for(const asset of Object.values(ARTIFACTS)){
    assert.match(asset.url,/^https:\/\/huggingface\.co\/openmirlab\/efficientat-onnx\/resolve\/[0-9a-f]{40}\//);
    assert.match(asset.sha256,/^[0-9a-f]{64}$/);assert.ok(Object.isFrozen(asset));
    revisions.add(new URL(asset.url).pathname.split('/')[4]);
  }
  assert.equal(revisions.size,1);assert.ok(Object.isFrozen(ARTIFACTS));
});
test('malformed sparse pairs fail frontend construction before model loading',()=>{
  const data=JSON.parse(new TextDecoder().decode(bytes.frontend));
  data.mel[0]=[{0:1,1:1,length:2}];
  assert.throws(()=>createFrontend(data),/frontend values/);
});
test('configuration requires valid runtime and complete URL/hash pairs',()=>{
  assert.throws(()=>createEfficientAT({}),/ort/);
  const {ort,fetch}=fixture();assert.throws(()=>createEfficientAT({ort,fetch,artifacts:{...artifacts,model:{url:'x'}}}),/SHA/);
});
test('invalid PCM, padding and pre-abort stop before any expensive work',async()=>{
  const {entry,calls}=fixture();
  for(const bad of [[],new Float32Array(),new Float32Array([NaN]),new Float32Array(513)])await assert.rejects(entry.analyze(bad));
  for(const padToSeconds of [-1,NaN,Infinity,true,.1])await assert.rejects(entry.analyze(pcm(),{padToSeconds}));
  const controller=new AbortController();controller.abort();await assert.rejects(entry.analyze(pcm(),{signal:controller.signal}),{name:'AbortError'});
  assert.deepEqual([calls.fetch,calls.create,calls.run],[0,0,0]);
});
test('reuse, result ownership, explicit padding and dispose/reload',async()=>{
  const {entry,calls}=fixture();const a=await entry.analyze(pcm()),b=await entry.analyze(pcm(),{padToSeconds:1});
  assert.equal(calls.create,1);assert.equal(calls.fetch,4);assert.equal(calls.run,2);assert.equal(entry.status,'ready');
  assert.equal(a.scores.length,527);assert.equal(a.embedding.length,384);assert.equal(b.audio.inputSamples,8000);assert.equal(b.audio.modelSamples,32000);assert.equal(b.audio.paddingSamples,24000);
  assert.notEqual(a.scores,b.scores);assert.equal(a.rankedTags[0].mid,'/mid/0');assert.equal(a.semantics.scope,b.semantics.scope);
  await entry.dispose();assert.equal(entry.status,'idle');assert.equal(calls.release,1);assert.equal(a.scores[0],.25);
  await entry.analyze(pcm());assert.equal(calls.create,2);assert.equal(calls.fetch,8);await entry.dispose();await entry.dispose();assert.equal(calls.release,2);
});
test('corrupt download fails before ORT construction',async()=>{const {entry,calls}=fixture({badHash:true});await assert.rejects(entry.analyze(pcm()),/SHA-256/);assert.equal(calls.create,0);assert.equal(entry.status,'idle');});
test('network failures can be retried',async()=>{
  const {ort,calls}=fixture();let tries=0;
  const fetch=async url=>{if(++tries===1)return new Response('',{status:503});return new Response(bytes[url.split('/').at(-1)]);};
  const entry=createEfficientAT({ort,artifacts,fetch});await assert.rejects(entry.analyze(pcm()),/503/);await entry.analyze(pcm());assert.equal(calls.run,1);await entry.dispose();
});
test('failed load is retryable and malformed loaded session is released',async()=>{
  const f=fixture({failLoad:true});await assert.rejects(f.entry.analyze(pcm()),/load failed/);await f.entry.analyze(pcm());assert.equal(f.calls.create,2);await f.entry.dispose();
  const wrong=fixture({wrongNames:true});await assert.rejects(wrong.entry.analyze(pcm()),/mel -> scores/);assert.equal(wrong.calls.release,1);
});
test('invalid tensors reject and temporary tensors are disposed',async()=>{const {entry,calls}=fixture({badOutput:true});await assert.rejects(entry.analyze(pcm()),/scores tensor/);assert.equal(calls.dispose,3);await entry.dispose();});
test('busy analysis/disposal reject; abort after inference suppresses result',async()=>{
  let finish;const pending=new Promise(resolve=>{finish=resolve;});const {entry,calls}=fixture({runPromise:pending});const controller=new AbortController();
  const first=entry.analyze(pcm(),{signal:controller.signal});
  while(calls.run===0)await new Promise(resolve=>setTimeout(resolve,1));
  await assert.rejects(entry.analyze(pcm()),/busy/);await assert.rejects(entry.dispose(),/busy/);
  controller.abort();finish();await assert.rejects(first,{name:'AbortError'});assert.equal(calls.dispose,3);await entry.dispose();
});
test('progress cancellation prevents inference and leaves reusable loaded session',async()=>{
  const {entry,calls}=fixture();const controller=new AbortController();
  await assert.rejects(entry.analyze(pcm(),{signal:controller.signal,onProgress:p=>{if(p.stage==='frontend')controller.abort();}}),{name:'AbortError'});
  assert.equal(calls.run,0);await entry.analyze(pcm());assert.equal(calls.create,1);await entry.dispose();
});
