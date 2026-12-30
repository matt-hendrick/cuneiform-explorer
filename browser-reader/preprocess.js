/* Single-face input. Ports detr_hf.preprocess and reader.face_arrays.face_sample_geom. */
async function loadImage(blob) {
  const bitmap=await createImageBitmap(blob,{colorSpaceConversion:'none'});
  try {
    const {width:w,height:h}=bitmap;
    if(w*h>16e6||Math.min(w,h)<32||Math.max(w,h)/Math.min(w,h)>6)throw Error('Choose a cropped photograph of one tablet surface.');
    const ctx=new OffscreenCanvas(w,h).getContext('2d',{willReadFrequently:true});
    ctx.drawImage(bitmap,0,0);
    return cv.matFromImageData(ctx.getImageData(0,0,w,h));
  } finally {bitmap.close()}
}
function detPixels(rgba) {
  const rgb=new cv.Mat(), image=new cv.Mat();
  try {
    cv.cvtColor(rgba,rgb,cv.COLOR_RGBA2RGB);
    const f=Math.min(1333/Math.max(rgb.cols,rgb.rows),800/Math.min(rgb.cols,rgb.rows));
    const h=Math.floor(rgb.rows*f+.5),w=Math.floor(rgb.cols*f+.5);
    cv.resize(rgb,image,new cv.Size(w,h),0,0,cv.INTER_LINEAR);
    const n=h*w, x=new Float32Array(3*n), data=image.data;
    for(let c=0;c<3;c++){
      const mean=Math.fround([123.675,116.28,103.53][c]), std=Math.fround([58.395,57.12,57.375][c]);
      for(let i=0;i<n;i++)x[c*n+i]=Math.fround(data[3*i+c]-mean)/std;
    }
    return {x,dims:[1,3,h,w]};
  } finally{rgb.delete();image.delete()}
}
function rotate(im,a) {
  const m=cv.getRotationMatrix2D(new cv.Point(im.cols/2,im.rows/2),a,1),d=new cv.Mat();
  try {
    cv.warpAffine(im,d,m,new cv.Size(im.cols,im.rows),cv.INTER_LINEAR,cv.BORDER_REPLICATE);
    return d;
  } finally {m.delete()}
}
function smoothProfile(im){
  const g=new cv.Mat(),gx=new cv.Mat(),gy=new cv.Mat(),mask=new cv.Mat(),kernel=cv.Mat.ones(15,15,cv.CV_8U);
  const p=new cv.Mat(im.rows,1,cv.CV_32F), eq=new cv.CLAHE(3,new cv.Size(8,8));
  try {
    eq.apply(im,g);g.convertTo(g,cv.CV_32F);
    cv.GaussianBlur(g,g,new cv.Size(0,0),1);
    cv.Sobel(g,gx,cv.CV_32F,1,0,3);cv.Sobel(g,gy,cv.CV_32F,0,1,3);
    cv.GaussianBlur(im,mask,new cv.Size(9,9),0);
    cv.threshold(mask,mask,0,255,cv.THRESH_BINARY|cv.THRESH_OTSU);
    cv.erode(mask,mask,kernel);
    const m=mask.data,x=gx.data32F,y=gy.data32F,w=im.cols,h=im.rows;
    for(let r=0;r<h;r++){
      let sum=0,n=0;
      for(let i=r*w+Math.floor(w*.15);i<r*w+Math.floor(w*.85);i++){
        if(m[i]){sum+=Math.abs(x[i])-.5*Math.abs(y[i]);n++}
      }
      p.data32F[r]=n?sum/n:0;
    }
    cv.GaussianBlur(p,p,new cv.Size(1,Math.max(3,(h/60)|1)),0);
    return p.data32F.slice();
  } finally{for(const v of [eq,g,gx,gy,mask,kernel,p])v.delete()}
}
function angle(gray){
  const small=new cv.Mat();
  let best=-1,angle=0;
  try{
    if(Math.max(gray.cols,gray.rows)>800)cv.resize(gray,small,new cv.Size(gray.cols>>1,gray.rows>>1));
    else gray.copyTo(small);
    for(let i=-6;i<=6;i++){
      const rotated=rotate(small,i/2);
      try{
        const p=smoothProfile(rotated);
        let sum=0,sum2=0;
        for(let j=1;j<p.length;j++){const d=p[j]-p[j-1];sum+=d;sum2+=d*d}
        const n=p.length-1,v=sum2/n-(sum/n)**2;
        if(v>best){best=v;angle=i/2}
      }finally{rotated.delete()}
    }
    return angle;
  }finally{small.delete()}
}
function faceSize(cols,rows,n){
  const s=64*n/rows;
  const h=Math.max(16,Math.floor(rows*s)),w=Math.max(16,Math.floor(cols*s));
  return {w,h,fits:w*h<=1e6&&n<=35};
}
// Start with complete width, allowing an extra estimated row. For very wide
// surfaces try a square. Re-detection on the edited crop is still required.
function smallerArea(cols,rows,n,pitch){
  if(!Number.isFinite(pitch)||pitch<=0)return;
  for(const full of [true,false]){
    for(let k=Math.min(34,n-1);k>0;k--){
      const height=Math.round(k*pitch),width=full?cols:Math.min(cols,height);
      if(height>=rows||Math.min(width,height)<32||Math.max(width,height)>6*Math.min(width,height))continue;
      if(faceSize(width,height,Math.round(height/pitch)+1).fits)return {cols,rows,width,height};
    }
  }
}
function facePixels(rgba,n,pitch){
  const {rows,cols}=rgba;
  const {w,h,fits}=faceSize(cols,rows,n);
  if(!fits){
    const error=Error('This photograph contains too much detail for one pass. Choose Adjust crop and frame a few complete lines.');
    error.area=smallerArea(cols,rows,n,pitch);
    throw error;
  }
  const gray=new cv.Mat(),scaled=new cv.Mat(),eq=new cv.CLAHE(2.5,new cv.Size(8,8));
  try{
    cv.cvtColor(rgba,gray,cv.COLOR_RGBA2GRAY);
    const a=angle(gray),rot=rotate(gray,a);
    try {eq.apply(rot,gray)}finally{rot.delete()}
    cv.resize(gray,scaled,new cv.Size(w,h),0,0,cv.INTER_AREA);
    const vh=h-h%16,vw=w-w%4,x=new Float32Array(vh*vw),src=scaled.data;
    for(let i=0;i<vh;i++)for(let j=0;j<vw;j++)x[i*vw+j]=(Math.fround(src[i*w+j]/255)-.5)/.25;
    // Keep the actual resize dimensions. Cropping the grid's trailing pixels does not change its scale.
    return {x,dims:[1,1,vh,vw],a,scaledWidth:w,scaledHeight:h};
  }finally{gray.delete();scaled.delete();eq.delete()}
}
