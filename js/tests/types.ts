import * as ort from 'onnxruntime-web';
import {createEfficientAT,outputSemantics,type Artifacts,type EfficientATResult} from '../index.js';
declare const artifacts:Artifacts;
const model=createEfficientAT({ort,artifacts});
const semantics=outputSemantics();
const rate:32000=semantics.sampleRate;
async function example(pcm:Float32Array):Promise<EfficientATResult>{
  const result=await model.analyze(pcm,{padToSeconds:10,onProgress:p=>{void p.stage;}});
  await model.dispose();return result;
}
void example;void rate;
