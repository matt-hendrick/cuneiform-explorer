// Integer edges within the displayed photo. Right and bottom are exclusive.
const clamp=(v,min,max)=>Math.min(max,Math.max(min,Math.round(v)));
const minimum=32;
export function moveBox([l,t,r,b],edge,dx,dy,w,h){
  if(edge==='move'){
    dx=clamp(dx,-l,w-r);
    dy=clamp(dy,-t,h-b);
    return [l+dx,t+dy,r+dx,b+dy];
  }
  if(edge.includes('w'))l=clamp(l+dx,0,r-minimum);
  if(edge.includes('e'))r=clamp(r+dx,l+minimum,w);
  if(edge.includes('n'))t=clamp(t+dy,0,b-minimum);
  if(edge.includes('s'))b=clamp(b+dy,t+minimum,h);
  return [l,t,r,b];
}
// Stored crops are always in original coordinates. A surface is a preview only.
export function editCrop(app,original,crop,surface){
  const [ox,oy]=surface?.crop??[0,0];
  const dialog=document.createElement('dialog');
  dialog.className='crop-editor';
  dialog.setAttribute('aria-labelledby','crop-title');
  dialog.innerHTML=`
    <header><h2 id="crop-title">Adjust crop</h2><output></output></header>
    <p id="crop-tip">${surface?'Drag inside to move the box. Drag corners to include complete lines.':'Drag the corners to frame one surface. Drag inside to move.'}<span> Arrow keys move the focused box or corner. Hold Shift for larger steps.</span></p>
    <div class="crop-mat">
      <div class="crop-source">
        <img alt="${surface?'Selected surface':'Original photograph'}" draggable="false">
        <div class="crop-frame" tabindex="0" role="group" aria-label="Move crop" aria-describedby="crop-tip" data-edge="move">
          <button data-edge="nw" aria-label="Top left corner"></button>
          <button data-edge="ne" aria-label="Top right corner"></button>
          <button data-edge="sw" aria-label="Bottom left corner"></button>
          <button data-edge="se" aria-label="Bottom right corner"></button>
        </div>
      </div>
    </div>
    <details><summary>${surface?'Surface':'Precise'} coordinates</summary><div class="crop-fields">
      ${['Left','Top','Right','Bottom'].map(name=>'<label>'+name+'<input type="number" step="1" inputmode="numeric"></label>').join('')}
    </div></details>
    <p role="alert"></p>
    <div class="crop-actions">
      <button data-reset>Reset</button><button data-cancel>Cancel</button><button data-apply>Use crop</button>
    </div>`;
  app.append(dialog);
  const get=s=>dialog.querySelector(s);
  const im=get('img'),frame=get('.crop-frame'),apply=get('[data-apply]'),error=get('[role=alert]');
  const inputs=[...dialog.querySelectorAll('input')];
  let box,initial,w,h,drag,busy=true,answer;
  function insidePhoto(){
    const [l,t,r,b]=box;
    return box.every(Number.isInteger)&&l>=0&&t>=0&&r<=w&&b<=h&&r-l>=minimum&&b-t>=minimum;
  }
  function render(updateInputs=true){
    const [l,t,r,b]=box;
    if(updateInputs)inputs.forEach((el,i)=>{el.value=box[i]});
    const width=r-l,height=b-t;
    const inside=insidePhoto();
    const valid=inside&&Math.max(width,height)<=6*Math.min(width,height);
    apply.disabled=busy||!valid;
    error.textContent=valid?'':inside?'Choose a less narrow area.':'Keep the crop inside the photo and at least 32 pixels on each side.';
    get('output').textContent=inside?width+' × '+height+' px':'';
    if(inside){
      Object.assign(frame.style,{left:100*l/w+'%',top:100*t/h+'%',width:100*width/w+'%',height:100*height/h+'%'});
    }
  }
  function reset(){box=initial.slice();drag=null;render()}
  for(const field of inputs)field.oninput=()=>{
    box=inputs.map(el=>el.valueAsNumber);
    render(false);
  };
  dialog.onkeydown=e=>{
    if(e.key==='Enter'&&(frame.contains(e.target)||inputs.includes(e.target))){
      e.preventDefault();
      if(!apply.disabled)apply.click();
    }
  };
  frame.onkeydown=e=>{
    const offset={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if(!offset||busy)return;
    e.preventDefault();
    const step=e.shiftKey?10:1;
    if(!insidePhoto())return reset();
    box=moveBox(box,e.target.dataset.edge,offset[0]*step,offset[1]*step,w,h);
    render();
  };
  frame.onpointerdown=e=>{
    if(!e.isPrimary||e.button!==0||busy)return;
    if(!insidePhoto())reset();
    e.preventDefault();
    e.target.focus({preventScroll:true});
    e.target.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,edge:e.target.dataset.edge,box:box.slice(),rect:im.getBoundingClientRect()};
  };
  frame.onpointermove=e=>{
    if(drag?.id!==e.pointerId)return;
    box=moveBox(drag.box,drag.edge,(e.clientX-drag.x)*w/drag.rect.width,(e.clientY-drag.y)*h/drag.rect.height,w,h);
    render();
  };
  frame.onlostpointercapture=()=>{drag=null};
  get('[data-reset]').onclick=reset;
  get('[data-cancel]').onclick=()=>dialog.close();
  apply.onclick=async()=>{
    if(busy||apply.disabled)return;
    busy=true;
    const [l,t,r,b]=box;
    const width=r-l,height=b-t;
    apply.disabled=true;
    get('[data-reset]').disabled=true;
    inputs.forEach(el=>{el.disabled=true});
    let bitmap;
    try{
      if(!surface&&width===w&&height===h){
        answer={crop:[0,0,w,h],photo:original.photo};
        dialog.close();
        return;
      }
      bitmap=await createImageBitmap(original.photo,{colorSpaceConversion:'none'});
      if(!dialog.open)return;
      if(surface?ox+w>bitmap.width||oy+h>bitmap.height:bitmap.width!==w||bitmap.height!==h)throw Error('Unexpected orientation');
      const x=ox+l,y=oy+t;
      const canvas=new OffscreenCanvas(width,height);
      canvas.getContext('2d').drawImage(bitmap,x,y,width,height,0,0,width,height);
      const photo=await canvas.convertToBlob({type:'image/jpeg',quality:.95});
      if(!dialog.open)return;
      answer={crop:[x,y,width,height],photo};
      dialog.close();
    }catch{
      busy=false;
      get('[data-reset]').disabled=false;
      inputs.forEach(el=>{el.disabled=false});
      render();
      error.textContent='Could not prepare this area. Try a smaller crop.';
    }finally{bitmap?.close()}
  };
  apply.disabled=get('[data-reset]').disabled=true;
  inputs.forEach(el=>{el.disabled=true});
  im.onload=()=>{
    w=im.naturalWidth;h=im.naturalHeight;
    if(surface&&(w!==surface.crop[2]||h!==surface.crop[3])){
      error.textContent='Surface dimensions changed. Cancel and choose Original.';
      return;
    }
    const [x,y,width,height]=crop??[0,0,w,h];
    initial=[x-ox,y-oy,x-ox+width,y-oy+height];
    inputs.forEach((el,i)=>{el.min=0;el.max=i%2?h:w;el.disabled=false});
    get('[data-reset]').disabled=false;
    busy=false;
    reset();
    frame.focus({preventScroll:true});
  };
  im.onerror=()=>{error.textContent='Could not display the photograph.'};
  im.src=(surface??original).url;
  return new Promise(resolve=>{
    dialog.onclose=()=>{dialog.remove();resolve(answer)};
    dialog.showModal();
  });
}
