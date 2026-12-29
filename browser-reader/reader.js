/** Offline single-surface Reader experiment. No network access to photographs. */
importScripts('cv-static.js','preprocess.js','ort.wasm.min.js');
ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
// stage.cjs embeds the selected periods and hashes from the verified archive.
const resources=Object.fromEntries([
  ...Object.entries(release.shared).map(([name,r])=>[name,r.sha256]),
  ...Object.values(release.periods).map(r=>[r.file,r.sha256])
]);
async function bytes(file){
  if(!Object.hasOwn(resources,file))throw Error('Unknown model.');
  const response=await fetch(file,{cache:'force-cache',credentials:'omit',mode:'same-origin',redirect:'error'});
  if(!response.ok)throw Error('The Reader files are unavailable. Try again when online.');
  const buffer=await response.arrayBuffer();
  const checksum=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',buffer)),v=>v.toString(16).padStart(2,'0')).join('');
  if(checksum!==resources[file])throw Error('The downloaded Reader file does not match this version. Reload and try again.');
  return new Uint8Array(buffer);
}
function linesOfSigns(out,h){
  const scores=out.scores.data,boxes=out.pred_boxes.data;
  const ranked=[];
  scores.forEach((v,i)=>{if(v>=.3)ranked.push(i)});
  if(ranked.length<3)throw Error('Too few signs detected. Choose a closer view of one inscribed surface.');
  ranked.sort((a,b)=>scores[b]-scores[a]);
  const heights=ranked.slice(0,300).map(i=>{
    const j=Math.floor(i/out.scores.dims.at(-1))*4;
    const center=boxes[j+1],radius=.5*boxes[j+3];
    return (Math.min(1,center+radius)-Math.max(0,center-radius))*h;
  }).sort((a,b)=>a-b);
  const median=(heights[(heights.length-1)>>1]+heights[heights.length>>1])/2;
  const ratio=h/median;
  const n=Math.max(1,ratio%1===.5?2*Math.round(ratio/2):Math.round(ratio));
  if(!Number.isFinite(n))throw Error('Cannot estimate sign height for this image.');
  return {n,count:heights.length};
}
async function readSigns(cells,period){
  importScripts('decoder.js');
  const vocab=SignDecoder.buildItos(JSON.parse(new TextDecoder().decode(await bytes('vocab.json'))));
  const {file,settings}=release.periods[period];
  const lm=SignDecoder.loadSignLM(await bytes(file));
  return SignDecoder.decodeFace(cells.data,cells.dims,vocab,lm,settings);
}
async function predict(key,photo,n,period,report=()=>{}){
  if(!Object.hasOwn(release.periods,period))throw Error('Unknown period.');
  self.cv=await self.cv;
  const started=performance.now();
  const img=await loadImage(photo);
  let pixels;
  const height=img.rows;
  try{pixels=key==='det'?detPixels(img):facePixels(img,n)}finally{img.delete()}
  report('loading');
  const session=await ort.InferenceSession.create(await bytes(key+'.onnx'),{executionProviders:['wasm'],enableCpuMemArena:false,enableMemPattern:false});
  try{
    report('running');
    const feed=new ort.Tensor('float32',pixels.x,pixels.dims);
    const before=performance.now();
    const result=await session.run({[session.inputNames[0]]:feed});
    const ms=performance.now()-before;
    try{
      if(key==='face')report('decoding');
      const data=key==='det'?linesOfSigns(result,height):await readSigns(result.cells,period);
      return {...data,ms,total:performance.now()-started,a:pixels.a};
    }finally{for(const value of Object.values(result))value.dispose()}
  }finally{await session.release()}
}
onmessage=async({data:{key,photo,n,period}})=>{
  try{postMessage({event:'done',result:await predict(key,photo,n,period,event=>postMessage({event}))})}
  catch(e){postMessage({event:'error',message:e.message||'Unable to read this surface.'})}
};
