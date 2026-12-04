/** Create a clean source-copy browser consumer for the real JS entry.
 * Reads: package js sources, verified export metadata and generated native fixtures.
 * No model/media is bundled in source; supplied binary folders remain external.
 */
import {readFile,mkdir,copyFile,cp,writeFile,realpath,lstat,unlink} from 'node:fs/promises';
import {resolve,join,dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
const repo=resolve(dirname(fileURLToPath(import.meta.url)),'..');
const args=process.argv.slice(2);
if(args.length!==4)throw new Error('Usage: node tools/prepare_js_consumer.mjs OUTPUT EXPORT_DIR FIXTURE_DIR ORT_DIST');
const [out,assets,fixtures,ort]=args.map(x=>resolve(x));
const ortSource=await realpath(ort),ortTarget=join(out,'ort');
if(ortSource===ortTarget)throw new Error('ORT_DIST must be outside the consumer output');
await mkdir(join(out,'vendor','efficientat'),{recursive:true});
for(const name of ['index.js','artifacts.js','frontend.js','spectral.js','index.d.ts','package.json','THIRD_PARTY_NOTICES.md'])await copyFile(join(repo,'js',name),join(out,'vendor','efficientat',name));
await cp(assets,join(out,'models'),{recursive:true,dereference:true});
await cp(fixtures,join(out,'fixtures'),{recursive:true,dereference:true});
const oldOrt=await lstat(ortTarget).catch(error=>{if(error.code!=='ENOENT')throw error;return null;});
if(oldOrt?.isSymbolicLink())await unlink(ortTarget);
await cp(ortSource,ortTarget,{recursive:true,dereference:true});
for(const name of ['index.html','verify.js'])await copyFile(join(repo,'tools','browser',name),join(out,name));
const receipt=JSON.parse(await readFile(join(assets,'verification.json'),'utf8'));
const mapping={model:'efficientat-mn04.onnx',frontend:'frontend.json',labels:'labels.json',mids:'mids.json'};
const artifacts=Object.fromEntries(Object.entries(mapping).map(([key,name])=>[key,{url:`./models/${name}`,sha256:receipt.files[name].sha256}]));
await writeFile(join(out,'config.json'),JSON.stringify({artifacts},null,2));
process.stdout.write(JSON.stringify({output:out,route:'copied runtime source + external ORT assets + verified model assets'},null,2)+'\n');
