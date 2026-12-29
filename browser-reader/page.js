import {checkImage} from './image-check.js';
import {linkReading,readingView,renderReading,revealBelowPhoto} from './result-view.js';
const app=document.getElementById('browser-reader');
const $=id=>app.querySelector('#'+id);
for(const link of app.querySelectorAll('[data-resource]'))link.href=new URL(link.dataset.resource,import.meta.url).href;
const period=$('period');
const pick=$('pick'), run=$('run'), status=$('status'), result=$('result');
const photo=new Image();
photo.id='photo';
photo.alt='Selected tablet surface';
const stage=document.createElement('div');
stage.className='stage';
stage.hidden=true;
stage.append(photo);
$('empty').after(stage);
// On phones the photograph panel is sticky (reader.css). Its toolbar and view choices scroll away (--reader-head)
// and lines scroll clear of the part that stays (--reader-sticky).
const panel=app.querySelector('.input'),frame=app.querySelector('.image');
new ResizeObserver(()=>{
  const head=frame.getBoundingClientRect().top-panel.getBoundingClientRect().top;
  app.style.setProperty('--reader-head',head+'px');
  app.style.setProperty('--reader-sticky',(panel.offsetHeight-head)+'px');
}).observe(panel);
const caption=$('selection'), legend=$('legend'), where=$('where'), marks=$('marks');
marks.querySelector('input').onchange=e=>stage.classList.toggle('no-marks',!e.target.checked);
const views=$('surfaces');
const suggest=$('suggest'),wordStatus=$('word-status'),copyWords=$('copy-words');
for(const control of [$('copy'),period,suggest,copyWords]){
  control.onfocus=()=>revealBelowPhoto(control,caption);
}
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
  showReading(undefined);
  stage.hidden=result.hidden=$('clear').hidden=$('copy').hidden=true;
  $('empty').hidden=$('intro').hidden=false;
  run.hidden=false;
  notify('');
  pick.focus();
}
$('clear').onclick=clear;
period.onchange=()=>{
  updateReadButton();
  if(!current)return;
  for(const item of choices)item.reading=undefined;
  select(current);
};
function select(item){
  if(pending)return;
  current=item;
  updateReadButton();
  for(const b of views.children)b.setAttribute('aria-pressed',String(b.textContent===item.name));
  photo.src=item.url;
  photo.alt=item.name==='Original'?'Original photograph':'Selected tablet surface';
  showReading(item.reading);
  const read=Boolean(item.reading);
  $('intro').hidden=read;
  run.hidden=read||item.overview;
  $('copy').hidden=result.hidden=!read;
  notify(item.overview?'Choose a surface to read.':read?'Check each line against the photograph.':'');
}
// The reading beside its photograph. The view module is the only reader of the worker's result.
let view;
function showReading(reading){
  suggest.parentElement.hidden=!reading;
  suggest.textContent=reading?.words?'Hide words':'Suggest words';
  copyWords.hidden=!reading?.words;
  wordStatus.textContent='';
  wordStatus.hidden=false;
  stage.querySelector('.overlay')?.remove();
  view=reading&&readingView(reading);
  result.replaceChildren();
  legend.replaceChildren();
  legend.hidden=marks.hidden=caption.hidden=where.hidden=true;
  if(!view)return;
  const svg=renderReading(view,{list:result,legend});
  where.hidden=false;
  where.textContent=svg?'Marks on the photograph show approximate sign and line locations.':'No locations are available for this reading.';
  if(svg){
    stage.append(svg);
    marks.hidden=caption.hidden=false;
  }
  linkReading(view,{list:result,svg,caption});
  if(reading.words)displayWords(reading);
  if(!svg)return;
  // Marks drawn on a photograph of another shape would point at the wrong signs.
  const shown=view;
  photo.decode().then(()=>{
    if(view!==shown)return;
    if(Math.abs(photo.naturalWidth/photo.naturalHeight-shown.width/shown.height)>.01*shown.width/shown.height){
      svg.remove();
      marks.hidden=caption.hidden=true;
      where.textContent='No locations are available for this view.';
    }
  },()=>{});
}
pick.onchange=async()=>{
  const file=pick.files[0];
  current=undefined;
  updateReadButton();
  if(!file)return;
  showReading(undefined);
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
    stage.hidden=$('clear').hidden=false;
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
function step(key,photo,n,pitch,detections){
  return new Promise((resolve,reject)=>{
    const w=new Worker(new URL(key==='words'?'./words.js':key==='layout'?'./surfaces.js':'./reader.js',import.meta.url));
    worker=w;
    const loading=key==='words'?'Loading word readings…':key==='layout'?'Locating surfaces…':key==='det'?'Loading the sign detector…':'Loading the sign reader…';
    const progress=key==='words'?text=>{wordStatus.textContent=text}:notify;
    progress(loading);
    w.onerror=()=>{w.terminate();reject(Error('The browser could not start the Reader. Check available memory and try again.'))};
    w.onmessage=({data:r})=>{
      if(w!==worker)return;
      if(r.event==='loading'){progress(loading);return}
      if(r.event==='decoding'){notify('Checking sign sequences…');return}
      if(r.event==='running'){progress(key==='words'?'Finding words…':key==='det'?'Measuring signs…':'Reading lines…');return}
      w.terminate();
      if(r.event==='error'){
        const text=/^(The Reader files|The downloaded Reader|Choose |Too few signs|Cannot estimate|This photograph)/.test(r.message)?r.message:'The browser could not read this image. Try a smaller crop or use the downloadable Reader.';
        reject(Error(text));
      }else resolve(r.result);
    };
    w.postMessage(key==='words'?{lines:current.reading.lines,period:period.value}:{key,photo,n,pitch,detections,period:period.value});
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
      current.overview=faces.length>1;
      choices=[current,...faces.map((f,i)=>({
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
    const {n,pitch,detections}=await step('det',file);
    if(id!==pending)return;
    const reading=await step('face',file,n,pitch,detections);
    if(id!==pending)return;
    if(!reading.lines.some(line=>line.length))throw Error('No signs were recognized. Try another crop.');
    current.reading=reading;
    reset();
    select(current);
    $('copy').focus();
  }catch(e){if(id===pending)notify(e.message,true)}
  finally{if(id===pending)reset()}
};
$('copy').onclick=async()=>{
  try{
    await navigator.clipboard.writeText(view.lines.map(line=>line.text).join('\n'));
    notify('Signs copied.');
  }catch{notify('Select and copy the signs manually.')}
};

// Word suggestions are a separate reading of the original signs. Never replace
// an unknown count with a specific number inferred during normalization.
function displayWords(reading){
  let gaps=false;
  for(const [i,row] of [...result.children].entries()){
    const signs=reading.lines[i],words=reading.words[i];
    if(!signs.length)continue;
    const text=document.createElement('div');
    text.className='words';
    if(!words?.length){text.textContent='…';gaps=true}
    for(const word of words??[]){
      const token=document.createElement('span');
      const uncertain=word.withheld||word.indices.some(j=>/^N\(/i.test(signs[j])||signs[j]==='<unk>');
      if(uncertain)gaps=true;
      token.textContent=uncertain?'…':word.text;
      token.dataset.slots=word.indices.join(' ');
      if(text.childElementCount)text.append(' ');
      text.append(token);
    }
    row.prepend(text);
  }
  wordStatus.textContent='Suggested readings'+(gaps?' · … means no reading':'');
  suggest.textContent='Hide words';
  copyWords.hidden=false;
}
suggest.onclick=async()=>{
  const reading=current?.reading;
  if(!reading)return;
  if(pending){
    reset();
    suggest.textContent='Suggest words';
    wordStatus.textContent='';
    return;
  }
  if(reading.words){
    const hidden=!copyWords.hidden;
    for(const line of result.querySelectorAll('.words'))line.hidden=hidden;
    suggest.textContent=hidden?'Show words':'Hide words';
    wordStatus.hidden=copyWords.hidden=hidden;
    return;
  }
  const id=pending=Symbol();
  period.disabled=true;
  for(const b of views.children)b.disabled=true;
  suggest.textContent='Cancel';
  try{
    const {words}=await step('words');
    if(id!==pending)return;
    if(!words.some(line=>line?.length))throw Error();
    reading.words=words;
    displayWords(reading);
  }catch{
    if(id!==pending)return;
    suggest.textContent='Suggest words';
    wordStatus.textContent='Could not suggest words. Check your connection or try another surface.';
  }finally{if(id===pending)reset()}
};
copyWords.onclick=async()=>{
  const text=[...result.children].map(li=>li.querySelector('.words')?.textContent??'').join('\n');
  try{
    await navigator.clipboard.writeText(text);
    notify('Suggested words copied.');
  }catch{notify('Select and copy the words manually.')}
};
