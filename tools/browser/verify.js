/** Exercise the copied public JS entry against independent native PCM references.
 * Reads: consumer config, canonical PCM, native references and caller-owned ORT.
 */
import {createEfficientAT} from './vendor/efficientat/index.js';
const status=document.getElementById('status');
const query=new URLSearchParams(location.search);
const reference=await(await fetch('./fixtures/reference.json')).json();
const artifacts=query.has('hosted')?undefined:(await(await fetch('./config.json')).json()).artifacts;
const state=window.result={state:'initializing',browser:navigator.userAgent,ort:'1.23.2',provider:'wasm',fixtures:[],sessions:0,releases:0};
state.assetRoute=query.has('hosted')?'pinned hosted default':'explicit verified local assets';
state.network=[];
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const ranking=a=>Array.from(a,(_,i)=>i).sort((i,j)=>a[j]-a[i]||i-j).slice(0,5);
function compare(result,item){
  let sd=0,ed=0,dot=0,nn=0,rr=0;
  for(let i=0;i<527;i++)sd=Math.max(sd,Math.abs(result.scores[i]-item.scores[i]));
  for(let i=0;i<384;i++){const a=result.embedding[i],b=item.embedding[i];ed=Math.max(ed,Math.abs(a-b));dot+=a*b;nn+=a*a;rr+=b*b;}
  const cosine=nn>0&&rr>0?dot/Math.sqrt(nn*rr):null,top=ranking(result.scores),native=ranking(item.scores);
  return {scoreMaxabs:sd,embeddingMaxabs:ed,embeddingCosine:cosine,top1Equal:top[0]===native[0],top5SetEqual:top.every(i=>native.includes(i)),
    pass:sd<=1e-4&&ed<=1e-3&&cosine!==null&&cosine>=.99999&&top[0]===native[0]&&top.every(i=>native.includes(i))};
}
try{
  ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./ort/',location.href).href;
  const runtime={Tensor:ort.Tensor,InferenceSession:{async create(...args){const native=await ort.InferenceSession.create(...args);state.sessions++;return {
    inputNames:native.inputNames,outputNames:native.outputNames,run:native.run.bind(native),async release(){state.releases++;await native.release();},
  };}}};
  const fetchAsset=async(url,options)=>{
    const response=await fetch(url,{...options,credentials:'omit'});
    const requested=new URL(url,location.href),resolved=new URL(response.url);
    state.network.push({requested:requested.origin+requested.pathname,resolved:resolved.origin+resolved.pathname,status:response.status,responseType:response.type,credentials:'omit'});
    return response;
  };
  const analyzer=createEfficientAT({ort:runtime,artifacts,fetch:fetchAsset});
  const selected=query.has('case')?reference.cases.filter(x=>x.name===query.get('case')):reference.cases;
  if(!selected.length)throw Error('No selected fixture');
  for(const item of selected){
    status.textContent=item.name;
    const bytes=await(await fetch('./fixtures/'+item.file)).arrayBuffer();
    const digest=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
    if(digest!==item.sha256)throw Error('Canonical PCM changed');
    const pcm=new Float32Array(bytes),start=performance.now();
    const result=await analyzer.analyze(pcm,{padToSeconds:item.padToSeconds??undefined});
    state.fixtures.push({name:item.name,samples:pcm.length,padding:item.padToSeconds,...compare(result,item),ms:performance.now()-start,audio:result.audio});
  }
  state.reused=state.sessions===1;
  const first=selected[0],pcm=new Float32Array(await(await fetch('./fixtures/'+first.file)).arrayBuffer());
  const before=await analyzer.analyze(pcm,{padToSeconds:first.padToSeconds??undefined});
  await analyzer.dispose();const after=await analyzer.analyze(pcm,{padToSeconds:first.padToSeconds??undefined});
  state.reloadEqual=same([...before.scores],[...after.scores])&&same([...before.embedding],[...after.embedding]);
  const abort=new AbortController();abort.abort();let aborted=false;
  try{await analyzer.analyze(pcm,{signal:abort.signal});}catch(e){aborted=e.name==='AbortError';}
  state.preAborted=aborted;await analyzer.dispose();
  state.allPassed=state.fixtures.every(x=>x.pass)&&state.reused&&state.reloadEqual&&state.preAborted&&state.sessions===2&&state.releases===2;
  state.state='completed';
}catch(error){state.state='failed';state.error=String(error);state.stack=error.stack;}
window.done=true;status.textContent=JSON.stringify(state,null,2);
