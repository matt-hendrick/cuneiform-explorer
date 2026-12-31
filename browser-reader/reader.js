/** Offline single-surface Reader experiment. No network access to photographs. */
importScripts('cv-static.js','preprocess.js','ort.wasm.min.js');
ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
function linesOfSigns(out,h,w){
  const scores=out.scores.data,boxes=out.pred_boxes.data;
  const ranked=[];
  scores.forEach((v,i)=>{if(v>=.3)ranked.push(i)});
  if(ranked.length<3)throw Error('Too few signs detected. Choose a closer view of one inscribed surface.');
  ranked.sort((a,b)=>scores[b]-scores[a]);
  const detections=[];
  const heights=ranked.slice(0,300).map(i=>{
    const j=Math.floor(i/out.scores.dims.at(-1))*4;
    const center=boxes[j+1],radius=.5*boxes[j+3];
    const top=Math.max(0,center-radius),bottom=Math.min(1,center+radius);
    const left=Math.max(0,boxes[j]-boxes[j+2]/2),right=Math.min(1,boxes[j]+boxes[j+2]/2);
    detections.push([(left+right)*w/2,(top+bottom)*h/2,scores[i]]);
    return (bottom-top)*h;
  }).sort((a,b)=>a-b);
  const median=(heights[(heights.length-1)>>1]+heights[heights.length>>1])/2;
  const ratio=h/median;
  const n=Math.max(1,ratio%1===.5?2*Math.round(ratio/2):Math.round(ratio));
  if(!Number.isFinite(n))throw Error('Cannot estimate sign height for this image.');
  return {n,count:heights.length,pitch:median,detections};
}
function usableDetections(detections,pitch){
  return Number.isFinite(pitch)&&pitch>0&&detections?.length>=3&&
    detections.every(([x,y,s])=>Number.isFinite(x)&&Number.isFinite(y)&&s>=.3&&s<=1);
}
// Fit each line to nearby detected signs without changing the transcription.
// Scores use distances in median sign heights. Penalize large shifts and
// abrupt changes between rows, preserving their order and minimum separation.
function alignRows(points,detections,pitch,height){
  if(!usableDetections(detections,pitch))return;
  const rows=points.filter(row=>row.length&&row.every(Boolean));
  const centers=rows.map(row=>{
    const ys=row.map(p=>p[1]).sort((a,b)=>a-b);
    return (ys[(ys.length-1)>>1]+ys[ys.length>>1])/2;
  });
  if(!rows.length||centers.some((y,i)=>i&&y<=centers[i-1]))return;
  const shifts=[0,-1,1,-2,2,-3,3,-4,4,-5,5,-6,6].map(n=>n/8);
  let states=[];
  for(const [i,row] of rows.entries()){
    const weights=row.map(([x])=>detections.map(([u,,s])=>s*Math.exp(-.5*((x-u)/(.6*pitch))**2)));
    const next=[];
    for(const shift of shifts){
      const dy=shift*pitch;
      if(row.some(([,y])=>y+dy<0||y+dy>=height))continue;
      let score=0;
      for(const [j,[,y]] of row.entries()){
        let best=0;
        for(let k=0;k<detections.length;k++){
          const d=(y+dy-detections[k][1])/(.3*pitch);
          best=Math.max(best,weights[j][k]*Math.exp(-.5*d*d));
        }
        score+=best;
      }
      score=score/row.length-.2*shift*shift;
      if(!i){next.push({score,shift});continue}
      const gap=(centers[i]-centers[i-1])/pitch;
      let previous=null,best=-Infinity;
      for(const state of states){
        const delta=shift-state.shift;
        if(gap+delta+1e-10<Math.min(.65,gap))continue;
        const value=state.score-.2*delta*delta;
        if(value>best){best=value;previous=state}
      }
      if(previous)next.push({score:score+best,shift,previous});
    }
    if(!next.length)return;
    states=next;
  }
  let state=states.reduce((a,b)=>a.score>=b.score?a:b);
  for(let i=rows.length-1;i>=0;i--){
    for(const point of rows[i])point[1]+=state.shift*pitch;
    state=state.previous;
  }
}
// Reader 1.0 photo navigation offsets in median sign heights, as used on tablet pages.
// The initial estimate uses the CTC emission. Alignment below refines its height.
const offsets={
  ach:[0.6057203301076614,-2.107470065280283],
  lb:[0.6607369758576869,-2.1458333722895],
  mb:[0.7585727327287092,-2.162846661064063],
  na:[0.6805555555555538,-2.053945249597423],
  nb:[0.6417798994974879,-2.016936154371689],
  oa:[0.7632531617490157,-2.0473837132167594],
  oakk:[0.7407282587683248,-2.0425676292449513],
  ob:[0.6021183033765716,-1.9154574628744019],
  ur3:[0.5650074171157147,-1.5827047497506026]
};
// Vertical display correction in detector heights at 0.25, 0.75, ... 2.75
// heights above an automatic surface's bottom. Keep the old x calibration.
const bottomPeriods=new Set(['na','ur3']);
function verticalOffset(distance){
  const knots=[.9085,1.4615,1.8265,2.0735,2.2415,2.2915];
  const t=Math.max(0,Math.min(5,2*distance-.5)),i=Math.min(4,Math.floor(t));
  return -(knots[i]+(t-i)*(knots[i+1]-knots[i]));
}
function positions(reading,pixels,width,height,period,pitch,detections,autoSize){
  const {a,scaledWidth,scaledHeight}=pixels;
  const {gridWidth,cell}=reading;
  const offset=offsets[period];
  const angle=a*Math.PI/180,cos=Math.cos(angle),sin=Math.sin(angle);
  const tenth=value=>Math.round(value*10)/10;
  // At an edge use at most half the remaining distance, as in the photo overlays.
  function shift(raw,delta,limit){
    const v=tenth(raw);
    return tenth(v+Math.max(-v/2,Math.min(delta,(limit-v)/2)));
  }
  function point(t,adjust){
    if(!offset||!Number.isFinite(pitch)||pitch<=0||pitch>height||!Number.isInteger(t)||t<0||
       t>=gridWidth*Math.floor(scaledHeight/16))return null;
    // Center of the 4 x 16 sample cell. Undo resize then rotate around the image center.
    const u=(t%gridWidth+.5)*4*width/scaledWidth-width/2;
    const v=(Math.floor(t/gridWidth)+.5)*16*height/scaledHeight-height/2;
    const x=shift(width/2+cos*u-sin*v,offset[0]*pitch,width);
    const raw=tenth(height/2+sin*u+cos*v);
    const dy=adjust?verticalOffset((height-raw)/pitch):offset[1];
    const y=shift(raw,dy*pitch,height);
    return x>=0&&x<width&&y>=0&&y<height?[x,y]:null;
  }
  // Manual crops and unsplit originals have no known surface boundary.
  // Keep the entire existing projection if any emission is unlocated.
  const project=adjust=>cell.map(row=>row.map(t=>point(t,adjust)));
  const complete=rows=>rows.every(row=>row.every(Boolean));
  let points=project(false);
  if(autoSize?.[0]===width&&autoSize[1]===height&&bottomPeriods.has(period)&&
     usableDetections(detections,pitch)&&complete(points)){
    const updated=project(true);
    if(complete(updated))points=updated;
  }
  alignRows(points,detections,pitch,height);
  // Context for navigation spans the surface. These strips can include adjacent rows.
  const bounds=points.map(row=>{
    const ys=row.filter(p=>p!==null).map(p=>p[1]).sort((a,b)=>a-b);
    if(!ys.length)return null;
    const y=(ys[(ys.length-1)>>1]+ys[ys.length>>1])/2;
    const size=Math.min(height,3*pitch);
    const top=Math.max(0,Math.min(height-size,y-size/2));
    return [0,top,width,Math.min(height,top+size)];
  });
  return {width,height,points,bounds};
}
// Match round(score, 3) on the stored binary float. toFixed handles near
// ties without first multiplying and rounding. Exact half-thousandths
// representable in binary are odd sixteenths: round those to even.
function roundedScore(score){
  if(Number.isInteger(score*16)&&score*1000%2===.5)return Math.floor(score*1000)/1000;
  return Number(score.toFixed(3));
}
function signProbabilities(raw,calibration){
  if(!calibration||!raw)return;
  const {edges,p}=calibration;
  return raw.map(line=>line.map(score=>{
    if(!Number.isFinite(score)||score<0||score>1)return null;
    const rounded=roundedScore(score);
    const i=edges.findIndex(edge=>edge>=rounded);
    return i<0?p.at(-1):p[i];
  }));
}
async function readSigns(cells,period,bytes){
  importScripts('decoder.js');
  const vocab=SignDecoder.buildItos(JSON.parse(new TextDecoder().decode(await bytes('vocab.json'))));
  const {file,settings}=release.periods[period];
  const lm=SignDecoder.loadSignLM(await bytes(file));
  postMessage({event:'decoding'});
  const reading=SignDecoder.decodeFace(cells.data,cells.dims,vocab,lm,settings);
  // Keep frame posteriors intact for diagnostics. Only signP can be displayed.
  reading.signP=signProbabilities(reading.confidence,release.periods[period].calibration);
  return reading;
}
async function predict(key,photo,n,period,report=()=>{},pitch,detections,autoSize,reused=false){
  if(!Object.hasOwn(release.periods,period))throw Error('Unknown period.');
  self.cv=await self.cv;
  const started=performance.now();
  const img=await loadImage(photo);
  let pixels;
  const height=img.rows,width=img.cols;
  try{pixels=key==='det'?detPixels(img):facePixels(img,n,pitch)}finally{img.delete()}
  report('loading');
  const models=Object.entries(release.shared).map(([file,ref])=>({file,...ref}));
  models.push(release.periods[period]);
  // Separate workers run in sequence. Face reading starts after the detector.
  const load=reused
    ?modelLoader(models.filter(ref=>ref.file!=='det.onnx'))
    :modelLoader(models,key==='face'?release.shared['det.onnx'].bytes:0);
  const bytes=file=>load(models.find(ref=>ref.file===file));
  const network=await bytes(key+'.onnx');
  report('preparing');
  const session=await ort.InferenceSession.create(network,{executionProviders:['wasm'],enableCpuMemArena:false,enableMemPattern:false});
  try{
    report('running');
    const feed=new ort.Tensor('float32',pixels.x,pixels.dims);
    const before=performance.now();
    const result=await session.run({[session.inputNames[0]]:feed});
    const ms=performance.now()-before;
    try{
      if(key==='face')report('language');
      const data=key==='det'?linesOfSigns(result,height,width):await readSigns(result.cells,period,bytes);
      if(key==='face')Object.assign(data,positions(data,pixels,width,height,period,pitch,detections,autoSize));
      return {...data,ms,total:performance.now()-started,a:pixels.a};
    }finally{for(const value of Object.values(result))value.dispose()}
  }finally{await session.release()}
}
onmessage=async({data:{key,photo,n,period,pitch,detections,autoSize,reused}})=>{
  try{postMessage({event:'done',result:await predict(key,photo,n,period,event=>postMessage({event}),pitch,detections,autoSize,reused)})}
  catch(e){postMessage({event:'error',message:e.message||'Unable to read this surface.',area:e.area})}
};
