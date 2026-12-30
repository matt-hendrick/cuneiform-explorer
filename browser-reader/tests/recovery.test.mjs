import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
const worker={performance,importScripts(){},ort:{env:{wasm:{}}},release:{periods:{na:{}}},cv:{},self:{cv:{}}};
for(const file of ['preprocess.js','reader.js'])runInNewContext(readFileSync(new URL('../'+file,import.meta.url),'utf8'),worker);
const surfaces=[
  {crop:[404,89,820,901],n:23,pitch:39.912089079618454},
  {crop:[422,1349,810,910],n:20,pitch:45.25503486394882}
];
test('guard emits local area for both oversized automatic surfaces before any model load',async()=>{
  for(const [i,r]of surfaces.entries()){
    const [,,cols,rows]=r.crop;
    const messages=[];
    let released=false;
    worker.loadImage=()=>({cols,rows,delete(){released=true}});
    worker.postMessage=data=>messages.push(structuredClone(data));
    await worker.onmessage({data:{key:'face',period:'na',n:r.n,pitch:r.pitch}});
    assert.ok(released);
    assert.equal(messages.length,1);
    assert.equal(messages[0].event,'error');
    assert.deepEqual(messages[0].area,{cols,rows,width:cols,height:[359,498][i]});
  }
});
test('guard before rotation matches previous formula and safe bounds under a one-row increase',()=>{
  let checks=0;
  for(const rows of [32,78,192,622,901,1933,2449]){
    for(const aspect of [.18,.5,.9,1,2,5.9]){
      const cols=Math.round(rows*aspect);
      if(cols<32||rows*cols>16e6)continue;
      for(const n of [4,9,13,16,21,25,35,36,89,150]){
        const pitch=rows/n;
        const f=64*n/rows;
        const oldArea=Math.max(16,Math.floor(rows*f))*Math.max(16,Math.floor(cols*f));
        const {w,h,fits}=worker.faceSize(cols,rows,n);
        assert.equal(w*h,oldArea);assert.equal(fits,n<=35&&oldArea<=1e6);
        if(fits)continue;
        const suggestion=worker.smallerArea(cols,rows,n,pitch);
        if(!suggestion)continue;
        const {width,height}=suggestion;
        assert.ok(width<=cols&&height<rows&&width>=32&&height>=32);
        assert.ok(Math.max(width,height)<=6*Math.min(width,height));
        for(const count of [Math.round(height/pitch),Math.round(height/pitch)+1]){
          assert.ok(worker.faceSize(width,height,count).fits,JSON.stringify({width,height,n,pitch,count}));
        }
        checks++;
      }
    }
  }
  assert.ok(checks>=50);
  assert.equal(worker.smallerArea(100,100,40,NaN),undefined);
  assert.equal(worker.smallerArea(32,32,40,.8),undefined);
});


test('deskew keeps the oriented input canvas dimensions at both angular limits',()=>{
  const scope={cv:{
    Point:class{constructor(x,y){this.x=x;this.y=y}},
    Size:class{constructor(width,height){this.width=width;this.height=height}},
    Mat:class{},
    getRotationMatrix2D:(center,angle,zoom)=>({center,angle,zoom,delete(){}}),
    warpAffine:(_im,target,m,size)=>Object.assign(target,{x:m.center.x,y:m.center.y,angle:m.angle,width:size.width,height:size.height})
  }};
  runInNewContext(readFileSync(new URL('../preprocess.js',import.meta.url),'utf8'),scope);
  for(const [cols,rows]of [[820,359],[359,820]])for(const angle of [-3,3]){
    assert.deepEqual(structuredClone(scope.rotate({cols,rows},angle)),{x:cols/2,y:rows/2,angle,width:cols,height:rows});
  }
});
