importScripts('cv-static.js','preprocess.js','layout.js');
onmessage=async({data:{photo}})=>{
  try{
    self.cv=await self.cv;
    const im=await loadImage(photo);
    try{
      const result=[];
      const faces=selectFaces(im);
      // A single upright photograph is already a reading input. Keep its original bytes.
      if(faces.length>1){
        for(const {box,name} of faces){
          const r=clipBox(im,box);
          result.push({name,box,crop:[r.x,r.y,r.width,r.height],photo:await cropJPEG(im,box)});
        }
      }
      postMessage({event:'done',result});
    }finally{im.delete()}
  }catch(e){postMessage({event:'error',message:e.message||'Cannot locate the tablet surfaces.'})}
};
