/* Browser counterpart of imaging.foreground_blobs and the portable local-photo
   (unknown object type) view filter v0. Only the two primary faces are read. */
importScripts('logo.js');
function border(gray,d){
  const w=gray.cols,h=gray.rows,g=gray.data,values=[];
  for(let y=0;y<h;y++){
    const a=y*w;
    if(y<d||y>=h-d)for(let x=0;x<w;x++)values.push(g[a+x]);
    for(let x=0;x<d;x++)values.push(g[a+x],g[a+w-1-x]);
  }
  values.sort((a,b)=>a-b);
  return p=>{
    const k=p*(values.length-1),i=Math.floor(k);
    return values[i]+(k-i)*(values[Math.ceil(k)]-values[i]);
  };
}
function candidates(rgba){
  const g=new cv.Mat(),blur=new cv.Mat(),m=new cv.Mat(),labels=new cv.Mat(),stats=new cv.Mat(),centers=new cv.Mat();
  const big=cv.Mat.ones(15,15,cv.CV_8U),small=cv.Mat.ones(7,7,cv.CV_8U);
  try{
    cv.cvtColor(rgba,g,cv.COLOR_RGBA2GRAY);
    const percentile=border(g,5),dark=percentile(.5)<128;
    const mode=dark?cv.THRESH_BINARY:cv.THRESH_BINARY_INV;
    cv.GaussianBlur(g,blur,new cv.Size(9,9),0);
    const otsu=cv.threshold(blur,m,0,255,mode|cv.THRESH_OTSU);
    const levels=dark?[...new Set([otsu,Math.floor(Math.max(30,percentile(.9)+18)),45,60,80,100])].sort((a,b)=>a-b):[otsu];
    const min=.004*g.rows*g.cols;
    let best=[],high=-1;
    for(const level of levels){
      cv.threshold(blur,m,level,255,mode);
      cv.morphologyEx(m,m,cv.MORPH_CLOSE,big);
      cv.morphologyEx(m,m,cv.MORPH_OPEN,small);
      const n=cv.connectedComponentsWithStats(m,labels,stats,centers,8,cv.CV_32S);
      const data=stats.data32S,blobs=[];
      for(let j=1;j<n;j++){
        const off=j*5;
        if(data[off+4]>=min)blobs.push(Array.from(data.subarray(off,off+5)));
      }
      if(!blobs.length)continue;
      blobs.sort((a,b)=>b[4]-a[4]);
      const [a,b]=blobs,stacked=b&&Math.abs(cx(a)-cx(b))<.3*a[2];
      const score=(b?b[4]/a[4]:0)+(stacked?.5:0)+.05*Math.min(6,blobs.length);
      if(score>high){best=blobs;high=score}
    }
    return best;
  } finally{for(const v of [g,blur,m,labels,stats,centers,big,small])v.delete()}
}
function clipBox(image,[x,y,w,h],pad=10){
  const l=Math.max(0,x-pad),t=Math.max(0,y-pad);
  return new cv.Rect(l,t,Math.min(image.cols,x+w+pad)-l,Math.min(image.rows,y+h+pad)-t);
}
const logo=Array.from(atob(logoBits),c=>Array.from({length:8},(_,i)=>(c.charCodeAt(0)>>(7-i))&1)).flat();
const nLogo=logo.reduce((a,b)=>a+b);
function isLogo(gray){
  const aspect=Math.max(gray.rows/gray.cols,gray.cols/gray.rows);
  if(aspect<1.3||aspect>2.6)return false;
  const rot=new cv.Mat(),t=new cv.Mat();
  try{
    if(gray.rows<gray.cols)cv.rotate(gray,rot,cv.ROTATE_90_COUNTERCLOCKWISE);
    else gray.copyTo(rot);
    cv.resize(rot,t,new cv.Size(48,88),0,0,cv.INTER_AREA);
    cv.threshold(t,t,0,255,cv.THRESH_BINARY|cv.THRESH_OTSU);
    const data=t.data,N=data.length;
    let a=0,b=0,c=0;
    for(let i=0;i<N;i++)if(data[i]){a++;b+=logo[i];c+=logo[N-i-1]}
    return (N*Math.max(b,c)-nLogo*a)>=.4*Math.sqrt(nLogo*(N-nLogo)*a*(N-a))&&a>0&&a<N;
  }finally{rot.delete();t.delete()}
}
function artefact(im,box){
  const roi=im.roi(clipBox(im,box)),g=new cv.Mat(),rgb=new cv.Mat(),hsv=new cv.Mat(),inner=im.roi(clipBox(im,box,0));
  const gi=new cv.Mat(),lap=new cv.Mat();
  try{
    cv.cvtColor(roi,g,cv.COLOR_RGBA2GRAY);
    const bg=Math.floor(border(g,4)(.5));
    cv.cvtColor(roi,rgb,cv.COLOR_RGBA2RGB);
    cv.cvtColor(rgb,hsv,cv.COLOR_RGB2HSV);
    const bin=new Array(12).fill(0),gray=g.data,hsvData=hsv.data;
    let fg=0,white=0,sat=0;
    for(let i=0;i<gray.length;i++)if(Math.abs(gray[i]-bg)>30){
      fg++;
      const j=3*i,s=hsvData[j+1],v=hsvData[j+2];
      if(s>100&&v>60){sat++;bin[Math.floor(hsvData[j]/15)]++}
      if(v>215&&s<40)white++;
    }
    if(sat>50&&sat>=.1*fg&&bin.filter(x=>x>=.08*sat).length>=4)return true;
    if(fg>0&&white>=.4*fg&&fg<.5*gray.length)return true;
    if(isLogo(g))return true;
    if(fg===0||Math.max(sat,white)<.5*fg)return false;
    cv.cvtColor(inner,gi,cv.COLOR_RGBA2GRAY);
    cv.Laplacian(gi,lap,cv.CV_32F);
    let total=0,n=0;
    const pixels=gi.data,d=lap.data32F;
    for(let i=0;i<pixels.length;i++)if(Math.abs(pixels[i]-bg)>30){total+=Math.abs(d[i]);n++}
    return n>=.95*pixels.length&&total<5*n;
  }finally{for(const v of [roi,g,rgb,hsv,inner,gi,lap])v.delete()}
}
const cx=a=>a[0]+a[2]/2,cy=a=>a[1]+a[3]/2;
const stacked=(a,b)=>Math.abs(cx(a)-cx(b))<.3*Math.max(a[2],b[2])&&Math.abs(cy(a)-cy(b))>=.5*Math.min(a[3],b[3]);
function joined(a,b){
  const dx=Math.min(a[0]+a[2],b[0]+b[2])-Math.max(a[0],b[0]);
  const dy=Math.min(a[1]+a[3],b[1]+b[3])-Math.max(a[1],b[1]);
  return dx>=-.10*Math.max(a[2],b[2])&&dy>=.3*Math.min(a[3],b[3])||
         dy>=-.10*Math.max(a[3],b[3])&&dx>=.3*Math.min(a[2],b[2]);
}
function columnsOf(blobs){
  let parts=blobs.map(b=>[b]);
  const left=a=>Math.min(...a.map(q=>q[0])),right=a=>Math.max(...a.map(q=>q[0]+q[2]));
  for(let i=0;i<parts.length;i++){
    for(let j=i+1;j<parts.length;j++){
      const a=parts[i],b=parts[j];
      if(Math.min(right(a),right(b))>Math.max(left(a),left(b))||a.some(s=>b.some(t=>joined(s,t)))){
        a.push(...b);parts.splice(j,1);i=-1;break;
      }
    }
  }
  return parts;
}
function pairs(blobs,max){
  const pairs=[];
  for(let i=0;i<blobs.length;i++)for(let j=i+1;j<blobs.length;j++){
    const a=blobs[i],b=blobs[j];
    if(Math.min(a[4],b[4])>=Math.max(.25*max,.5*Math.max(a[4],b[4]))&&stacked(a,b))pairs.push([a,b]);
  }
  return pairs.sort((a,b)=>b[0][4]+b[1][4]-a[0][4]-a[1][4]);
}
function selectFaces(im){
  const blobs=candidates(im);
  if(!blobs.length)return [];
  let keep=blobs.filter(b=>!artefact(im,b));
  if(!keep.length)return [];
  const biggest=keep[0][4];
  keep=keep.filter(b=>b[4]>=.04*biggest);
  let faces=keep.slice(0,2);
  if(faces.length===2&&!stacked(...faces)){
    const objects=columnsOf(keep).filter(g=>pairs(g,biggest).length);
    const first=pairs(keep,biggest)[0];
    if(objects.length<2&&first&&first[0][4]+first[1][4]>=.8*(faces[0][4]+faces[1][4]))faces=first;
  }
  faces.sort((a,b)=>a[1]-b[1]);
  return faces.map((face,i)=>({name:i?'reverse':'obverse',box:face.slice(0,4)}));
}
async function cropJPEG(im,box){
  const roi=im.roi(clipBox(im,box)),src=new cv.Mat();
  try{
    roi.copyTo(src);
    const ctx=new OffscreenCanvas(src.cols,src.rows).getContext('2d');
    ctx.putImageData(new ImageData(new Uint8ClampedArray(src.data),src.cols,src.rows),0,0);
    return await ctx.canvas.convertToBlob({type:'image/jpeg',quality:.95});
  }finally{src.delete();roi.delete()}
}
