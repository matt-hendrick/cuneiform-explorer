import {checkImage} from './image-check.js';
const app=document.getElementById('browser-reader');
const $=id=>app.querySelector('#'+id);
for(const link of app.querySelectorAll('[data-resource]'))link.href=new URL(link.dataset.resource,import.meta.url).href;
const period=$('period');
const pick=$('pick'), run=$('run'), status=$('status'), result=$('result');
const photo=new Image();
photo.id='photo';
photo.alt='Selected tablet surface';
photo.hidden=true;
$('empty').after(photo);
const views=$('surfaces');
let pending, worker, url, current, choices=[];
const notify=(text,error=false)=>{status.classList.toggle('error',error);status.textContent=text};
// A selected file still needs to pass validation and image decoding.
function updateReadButton(){
  run.disabled=!current?.photo||!period.value;
}
function reset(){
  pending=undefined;
  worker?.terminate();
  worker=undefined;
  run.textContent='Read signs';
  updateReadButton();
  for(const b of views.children)b.disabled=false;
  period.disabled=false;
  app.querySelector('.progress').hidden=true;
}
function clear(){
  pick.value='';
  current=undefined;
  reset();
  if(url)URL.revokeObjectURL(url);
  for(const item of choices)if(item.url!==url)URL.revokeObjectURL(item.url);
  choices=[];
  views.replaceChildren();
  views.hidden=true;
  url=undefined;
  photo.removeAttribute('src');
  photo.hidden=result.hidden=$('clear').hidden=$('copy').hidden=true;
  $('empty').hidden=$('intro').hidden=false;
  result.replaceChildren();
  run.hidden=false;
  notify('');
  pick.focus();
}
$('clear').onclick=clear;
period.onchange=()=>{
  updateReadButton();
  if(!current)return;
  for(const item of choices)item.lines=undefined;
  select(current);
};
function select(item){
  if(pending)return;
  current=item;
  updateReadButton();
  for(const b of views.children)b.setAttribute('aria-pressed',String(b.textContent===item.name));
  photo.src=item.url;
  photo.alt=item.name==='Original'?'Original photograph':'Selected tablet surface';
  result.replaceChildren();
  if(item.lines){
    for(const line of item.lines){
      const li=document.createElement('li');
      li.textContent=line.map(t=>t==='<unk>'?'x':t).join(' ')||'—';
      result.append(li);
    }
  }
  $('intro').hidden=Boolean(item.lines);
  run.hidden=Boolean(item.lines)||item.overview;
  $('copy').hidden=result.hidden=!item.lines;
  notify(item.overview?'Choose a surface to read.':item.lines?'Check each line against the photograph.':'');
}
pick.onchange=async()=>{
  const file=pick.files[0];
  current=undefined;
  updateReadButton();
  if(!file)return;
  let src;
  try{
    const {w,h}=await checkImage(file);
    if(file!==pick.files[0])return;
    src=URL.createObjectURL(file);
    url=src;
    photo.src=src;
    await photo.decode();
    if(src!==url||file!==pick.files[0])return;
    if(photo.naturalWidth*photo.naturalHeight!==w*h)throw Error('The image dimensions could not be verified.');
    if(!window.Worker||!window.OffscreenCanvas||!window.WebAssembly||!window.crypto.subtle)throw Error('This browser cannot run the Reader. Try a recent desktop browser.');
    photo.hidden=$('clear').hidden=false;
    $('empty').hidden=true;
    reset();
    select({name:'Original',photo:file,url:src});
    (period.value?run:period).focus();
  }catch(err){
    if(file!==pick.files[0])return;
    clear();
    notify(err instanceof DOMException?'Cannot open this image. Try a JPEG, PNG or WebP.':err.message,true);
  }
};
function step(key,photo,n){
  return new Promise((resolve,reject)=>{
    const w=new Worker(new URL(key==='layout'?'./surfaces.js':'./reader.js',import.meta.url));
    worker=w;
    const loading=key==='layout'?'Locating surfaces…':key==='det'?'Loading the sign detector…':'Loading the sign reader…';
    notify(loading);
    w.onerror=()=>{w.terminate();reject(Error('The browser could not start the Reader. Check available memory and try again.'))};
    w.onmessage=({data:r})=>{
      if(w!==worker)return;
      if(r.event==='loading'){notify(loading);return}
      if(r.event==='decoding'){notify('Checking sign sequences…');return}
      if(r.event==='running'){notify(key==='det'?'Measuring signs…':'Reading lines…');return}
      w.terminate();
      if(r.event==='error'){
        const text=/^(The Reader files|The downloaded Reader|Choose |Too few signs|Cannot estimate|This photograph)/.test(r.message)?r.message:'The browser could not read this image. Try a smaller crop or use the downloadable Reader.';
        reject(Error(text));
      }else resolve(r.result);
    };
    w.postMessage({key,photo,n,period:period.value});
  });
}
run.onclick=async()=>{
  if(pending){reset();notify('Reading cancelled.');return}
  const file=current?.photo;
  if(!file)return;
  const id=Symbol();
  pending=id;run.textContent='Cancel';
  period.disabled=true;
  for(const b of views.children)b.disabled=true;
  app.querySelector('.progress').hidden=false;
  try{
    if(!choices.length){
      const faces=await step('layout',file);
      if(id!==pending)return;
      choices=[{name:'Original',photo:file,url,overview:faces.length>1},...faces.map((f,i)=>({
        name:'Surface '+(i+1),photo:f.photo,url:URL.createObjectURL(f.photo)
      }))];
      if(faces.length){
        for(const item of choices){
          const button=document.createElement('button');
          button.type='button';
          button.textContent=item.name;
          button.onclick=()=>select(item);
          views.append(button);
        }
        views.hidden=false;
        reset();
        select(choices[1]);
        notify('Two faces found. Choose the surface you want to read.');
        views.children[1].focus();
        return;
      }
    }
    const {n}=await step('det',file);
    if(id!==pending)return;
    const {lines}=await step('face',file,n);
    if(id!==pending)return;
    if(!lines.some(line=>line.length))throw Error('No signs were recognized. Try another crop.');
    current.lines=lines;
    reset();
    select(current);
    $('copy').focus();
  }catch(e){if(id===pending)notify(e.message,true)}
  finally{if(id===pending)reset()}
};
$('copy').onclick=async()=>{
  try{
    await navigator.clipboard.writeText(Array.from(result.children,li=>li.textContent).join('\n'));
    notify('Signs copied.');
  }catch{notify('Select and copy the signs manually.')}
};
