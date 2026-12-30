/* Stage only the browser bundle. The source model assets come from export_periods.py. */
const fs=require('node:fs'),crypto=require('node:crypto'),path=require('node:path');
process.chdir(__dirname);
const root='dist';
const assets='assets';
const arg=process.argv[2]||'--periods=ur3';
if(!arg.startsWith('--periods=')||process.argv.length>3)throw Error('Use --periods=ur3,ob,...');
const chosen=arg.slice('--periods='.length).split(',');
const {version,periods,shared}=JSON.parse(fs.readFileSync(path.join(assets,'periods.json'),'utf8'));
if(version!=='1.0')throw Error('Requires Reader 1.0');
for(const p of chosen)if(!Object.hasOwn(periods,p)||periods[p].experimental)throw Error('Unsupported period '+p);
if(new Set(chosen).size!==chosen.length)throw Error('Duplicate period');
const tables=require('./calibration.cjs')(require('./calibration-1.0.json'),chosen);
const release={version,shared,periods:Object.fromEntries(chosen.map(k=>[k,{...periods[k],...tables[k]}]))};
const text=name=>fs.readFileSync(name,'utf8').replace(/\r\n/g,'\n');
function digest(p){
  const file=fs.openSync(p,'r'),hash=crypto.createHash('sha256'),buf=Buffer.alloc(1<<20);
  try{
    let n;while((n=fs.readSync(file,buf))>0)hash.update(buf.subarray(0,n));
    return hash.digest('hex');
  }finally{fs.closeSync(file)}
}
fs.mkdirSync(root,{recursive:true});
const files=new Set();
function put(name,data){
  if(name!==path.basename(name)||files.has(name))throw Error('Unexpected asset name '+name);
  fs.writeFileSync(path.join(root,name),data);
  files.add(name);
}
function copy(dir,name,sha){
  if(!/^[a-zA-Z0-9._-]+$/.test(name)||files.has(name))throw Error('Unexpected filename '+name);
  const source=path.join(dir,name),target=path.join(root,name);
  const hash=digest(source);
  if(sha&&hash!==sha)throw Error('Asset digest mismatch '+name);
  if(!fs.existsSync(target)||digest(target)!==hash)fs.copyFileSync(source,target);
  files.add(name);
}
for(const [name,r] of Object.entries(shared))copy(assets,name,r.sha256);
for(const p of Object.values(release.periods))copy(assets,p.file,p.sha256);
for(const name of ['NOTICE.md','NOTICES.json'])copy(assets,name);
for(const name of ['reader.css','photo-panel.css','page.js','crop.js','result-view.js','photo-panel.js','image-check.js','cv-static.js','preprocess.js','decoder.js','surfaces.js','layout.js','logo.js'])put(name,text(name));
put('reader.js','const release='+JSON.stringify(release)+';\n'+text('model-files.js')+text('reader.js'));
const options=chosen.map(k=>{
  if(!/^[a-z0-9]+$/.test(k)||!/^[-A-Za-z ]+$/.test(periods[k].name))throw Error('Invalid period');
  return '<option value="'+k+'">'+periods[k].name+'</option>';
}).join('');
const head=chosen.length===1
  ?text('index.html').replace('Read a tablet photograph','Read '+periods[chosen[0]].name+' signs').replace(/<label class="period">.*?<\/label>/,'<input type="hidden" id="period" value="'+chosen[0]+'">')
  :text('index.html').replace('<!--periods-->','<option value="">Choose a period</option>'+options);
require('./stage-words.cjs')({chosen,assets,put,copy,text});
put('index.html',head);
for(const name of ['ort.wasm.min.js','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm'])copy('node_modules/onnxruntime-web/dist',name);
put('libraries.txt',[
  'Browser word tables adapt the Cuneiform Reader 1.0 word models for local lookup. Project contributions are licensed CC BY-NC-SA 4.0. See NOTICE.md for credits and terms.',
  'Cuneiform browser reader\n'+text('LICENSE'),
  'ONNX Runtime Web 1.31.1 (WebAssembly, CPU). Microsoft Corporation.\n'+text('licenses/onnxruntime-MIT.txt'),
  'OpenCV.js (@techstark/opencv-js 5.0.0-release.1)\nModified to precompile Emscripten JavaScript wrappers.\n'+text('licenses/opencv-apache.txt'),
  'Sign decoder float32 math adapted from NumPy.\n'+text('licenses/numpy-BSD.txt')
].join('\n\n'));
const checksums=[];
let total=0;
for(const name of fs.readdirSync(root).sort()){
  if(name==='SHA256SUMS')continue;
  if(!files.has(name))throw Error('Unexpected file in dist: '+name+'. Start from an empty output folder.');
  const target=path.join(root,name);total+=fs.statSync(target).size;
  checksums.push(digest(target)+'  '+name);
}
put('SHA256SUMS',checksums.join('\n')+'\n');
console.log('Browser reader',files.size,'files,',total,'bytes');
