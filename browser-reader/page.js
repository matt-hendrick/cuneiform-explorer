import {editCrop} from './crop.js';
import {checkImage} from './image-check.js';
import {labelWord,linkReading,mountPhoto,readingView,renderReading,revealBelowPhoto} from './result-view.js';
import {initLayers,photoToolsHtml} from './photo-panel.js';
const app=document.getElementById('browser-reader');
const $=id=>app.querySelector('#'+id);
for(const link of app.querySelectorAll('[data-resource]'))link.href=new URL(link.dataset.resource,import.meta.url).href;
const period=$('period');
const pick=$('pick'), run=$('run'), status=$('status'), result=$('result');
const photo=new Image();
photo.id='photo';
photo.alt='Selected tablet surface';
// The photograph panel is the Explorer tablet page's (photo-panel.js): its layer switches, zoom and line toolbar.
const panel=app.querySelector('.input'),frame=app.querySelector('.image');
$('photo-tools').outerHTML=photoToolsHtml(['dots','paths','confidence'],false);
const layers=panel.querySelector('[data-layers]'),tools=panel.querySelector('[data-tools]');
layers.hidden=true;
initLayers(panel);
// A reading's panel replaces the stage; the photograph is shown plain until then.
let stage,shown;
function plainStage(){
  shown?.dispose();
  shown=undefined;
  const fresh=document.createElement('div');
  fresh.className='stage';
  fresh.hidden=stage?.hidden??true;
  fresh.append(photo);
  if(stage)stage.replaceWith(fresh);
  else $('empty').after(fresh);
  stage=fresh;
  tools.hidden=layers.hidden=true;
  layers.disabled=true;
}
plainStage();
// On phones the photograph panel is sticky (reader.css). Its heading, view choices and layer switches scroll away
// (--reader-head); the zoom and line toolbar, photograph and caption stay, and lines scroll clear of them (--reader-sticky).
new ResizeObserver(()=>{
  const head=(tools.hidden?frame:tools).getBoundingClientRect().top-panel.getBoundingClientRect().top;
  app.style.setProperty('--reader-head',head+'px');
  app.style.setProperty('--reader-sticky',(panel.offsetHeight-head)+'px');
}).observe(panel);
const caption=$('selection'), legend=$('legend'), where=$('where');
const views=$('surfaces'),adjust=$('adjust');
const cropAdvice='This surface is too large for one pass. Choose Adjust crop to start with a smaller area.';
function refreshViews(){
  views.replaceChildren();
  for(const item of choices){
    const b=document.createElement('button');
    b.type='button';
    b.textContent=item.name;
    b.onclick=()=>select(item);
    views.append(b);
  }
  views.hidden=choices.length<2;
}
adjust.onclick=async()=>{
  const original=choices[0];
  if(!original||pending&&!current.reading)return;
  const surface=current.suggestion?current:current.surface;
  const edited=await editCrop(app,original,current.suggestion??current.crop,surface);
  if(!edited||choices[0]!==original)return;
  if(pending)reset();
  const name=current.suggestion?current.name+' crop':current.custom?current.name:'My crop';
  const previous=choices.find(item=>item.name===name);
  const item={name,surface,custom:true,crop:edited.crop,photo:edited.photo,url:URL.createObjectURL(edited.photo)};
  choices=choices.filter(item=>item!==previous);
  choices.push(item);
  refreshViews();
  select(item);
  if(previous)URL.revokeObjectURL(previous.url);
  notify('Your crop is ready. Choose Read photo to read this area.');
  (period.value?run:period).focus();
};
const suggest=$('suggest'),wordStatus=$('word-status'),copyWords=$('copy-words');
for(const control of [$('copy'),period,suggest,copyWords]){
  control.onfocus=()=>revealBelowPhoto(control,caption);
}
const activity=$('activity'),phase=$('phase'),amount=$('amount');
function progress(text){
  activity.hidden=false;
  if(phase.textContent!==text)phase.textContent=text;
}
let pending, worker, url, current, choices=[];
const notify=(text,error=false)=>{status.classList.toggle('error',error);status.textContent=text};
// A selected file still needs to pass validation and image decoding.
function updateReadButton(){
  run.disabled=!current?.photo||!period.value;
}
function reset(keepActivity=false){
  pending=undefined;
  adjust.disabled=false;
  worker?.terminate();
  worker=undefined;
  run.textContent='Read photo';
  updateReadButton();
  for(const b of views.children)b.disabled=false;
  period.disabled=false;
  if(!keepActivity){
    activity.hidden=true;
    phase.textContent=amount.textContent='';
  }
}
function clear(){
  pick.value='';
  adjust.hidden=true;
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
  if(pending)reset();
  updateReadButton();
  if(!current)return emitLines();
  for(const item of choices)item.reading=undefined;
  select(current);
};
function select(item){
  if(pending){
    if(item===current||!current?.reading)return;
    reset(); // Switching surfaces cancels only the unfinished word suggestions.
  }
  current=item;
  updateReadButton();
  for(const b of views.children)b.setAttribute('aria-pressed',String(b.textContent===item.name));
  photo.src=item.url;
  photo.alt=item.name==='Original'?'Original photograph':'Selected tablet surface';
  showReading(item.reading);
  const read=Boolean(item.reading);
  $('intro').hidden=read;
  run.hidden=read;
  $('copy').hidden=result.hidden=!read;
  if(item.suggestion)return notify(cropAdvice,true);
  notify(read?'Check the reading against the photograph, especially numbers and units.':choices.length>1?'Choose a surface, or Original if the photograph shows just one.':'');
}
// The reading beside its photograph. The view module is the only reader of the worker's result.
let view;
function showFirstLine(){
  if(document.activeElement!==$('copy'))return;
  if(!caption.hidden)revealBelowPhoto($('copy'),caption);
  // A large photograph can push the first result off screen, even without overlays.
  const first=result.querySelector('.sign');
  if(first&&first.getBoundingClientRect().bottom>innerHeight){
    first.scrollIntoView({block:'center',inline:'nearest'});
    if(!caption.hidden)revealBelowPhoto($('copy'),caption);
  }
}
// Local consumers get a copy of the original signs, never the photograph or word suggestions.
function emitLines(reading){
  const lines=reading?.lines.map(line=>line.slice())??[];
  app.dispatchEvent(new CustomEvent('reader:lines',{bubbles:true,detail:{lines}}));
}
function showReading(reading){
  emitLines(reading);
  suggest.parentElement.hidden=!reading;
  suggest.textContent=reading?.words?'Hide words':'Retry words';
  copyWords.hidden=!reading?.words;
  wordStatus.textContent='';
  wordStatus.hidden=false;
  plainStage();
  view=reading&&readingView(reading);
  result.replaceChildren();
  legend.replaceChildren();
  legend.hidden=caption.hidden=where.hidden=true;
  if(!view)return;
  renderReading(view,{list:result,legend});
  where.hidden=false;
  where.textContent=view.located?'Marks on the photograph show approximate sign and line locations.':'No locations are available for this reading.';
  const early=linkReading(view,{list:result,photo:null,caption});
  if(reading.words)displayWords(reading);
  if(!view.located)return;
  // Marks drawn on a photograph of another shape would point at the wrong signs.
  const current=view;
  photo.decode().then(()=>{
    if(view!==current)return;
    if(Math.abs(photo.naturalWidth/photo.naturalHeight-current.width/current.height)>.01*current.width/current.height){
      where.textContent='No locations are available for this view.';
      return;
    }
    shown=mountPhoto(current,{fig:panel,photo});
    caption.hidden=false;
    // A sign chosen while the photograph was decoding stays chosen.
    linkReading(current,{list:result,photo:shown,caption,selected:early.selected()});
    // Mounting the sticky photo can cover the focused control on a phone.
    requestAnimationFrame(()=>{
      if(view===current)showFirstLine();
    });
  },()=>{});
}
pick.onchange=async()=>{
  const file=pick.files[0];
  if(pending)reset();
  current=undefined;
  updateReadButton();
  if(!file)return emitLines();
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
    choices=[{name:'Original',photo:file,url:src,locate:true}];
    adjust.hidden=false;
    select(choices[0]);
    (period.value?run:period).focus();
  }catch(err){
    if(file!==pick.files[0])return;
    clear();
    notify(err instanceof DOMException?'Cannot open this image. Try a JPEG, PNG or WebP.':err.message,true);
  }
};
function step(key,photo,n,pitch,detections,reused=false){
  return new Promise((resolve,reject)=>{
    const w=new Worker(new URL(key==='words'?'./words.js':key==='layout'?'./surfaces.js':'./reader.js',import.meta.url));
    worker=w;
    const loading=key==='words'?'Reading words…':key==='layout'?'Locating surfaces…':key==='det'?'Loading the sign detector…':'Loading the sign reader…';
    progress(loading);
    w.onerror=()=>{w.terminate();reject(Error('The browser could not start the Reader. Check available memory and try again.'))};
    w.onmessage=({data:r})=>{
      if(w!==worker)return;
      if(r.event==='loading'){progress(loading);return}
      if(r.event==='bytes'){
        // The sign workers share one byte total. Words are a separate download.
        if(key!=='words')progress('Loading sign files…');
        const text=Math.floor(r.loaded/1e6)+' of '+Math.ceil(r.total/1e6)+' MB';
        if(amount.textContent!==text)amount.textContent=text;
        return;
      }
      if(r.event==='checking')return;
      amount.textContent='';
      if(r.event==='language'){progress('Loading sign sequences…');return}
      if(r.event==='decoding'){progress('Checking sign sequences…');return}
      if(r.event==='preparing'){progress(key==='det'?'Preparing the sign detector…':'Preparing the sign reader…');return}
      if(r.event==='running'){progress(key==='words'?'Reading words…':key==='det'?'Measuring signs…':'Reading lines…');return}
      w.terminate();
      if(r.event==='error'){
        const text=/^(The Reader files|The downloaded Reader|Choose |Too few signs|Cannot estimate|This photograph)/.test(r.message)?r.message:'The browser could not read this image. Try a smaller crop or use the downloadable Reader.';
        reject(Object.assign(Error(text),{area:r.area}));
      }else resolve(r.result);
    };
    const autoSize=key==='face'&&current.automatic?current.crop.slice(2):undefined;
    w.postMessage(key==='words'?{lines:current.reading.lines,period:period.value}:{key,photo,n,pitch,detections,period:period.value,autoSize,reused});
  });
}
run.onclick=async()=>{
  if(pending){reset();notify('Reading cancelled.');return}
  const file=current?.photo;
  if(!file)return;
  const id=Symbol();
  pending=id;run.textContent='Cancel';
  period.disabled=adjust.disabled=true;
  for(const b of views.children)b.disabled=true;
  notify('');
  try{
    if(current.locate){
      const faces=await step('layout',file);
      if(id!==pending)return;
      current.locate=false;
      if(faces.length){
        choices.splice(1,0,...faces.map((f,i)=>({
          name:'Surface '+(i+1),automatic:true,crop:f.crop,photo:f.photo,url:URL.createObjectURL(f.photo)
        })));
        refreshViews();
        reset();
        select(choices[1]);
        views.children[1].focus();
        return;
      }
    }
    // Sign geometry depends only on this surface. Each new crop has its own view.
    const reused=!!current.geometry;
    if(!reused){
      const geometry=await step('det',file);
      if(id!==pending)return;
      current.geometry=geometry;
    }
    const {n,pitch,detections}=current.geometry;
    const reading=await step('face',file,n,pitch,detections,reused);
    if(id!==pending)return;
    if(!reading.lines.some(line=>line.length))throw Error('No signs were recognized. Try another crop.');
    current.suggestion=undefined;
    current.reading=reading;
    reset(true);
    select(current);
    $('copy').focus();
    void findWords(reading,true);
    requestAnimationFrame(showFirstLine);
  }catch(e){
    if(id!==pending)return;
    if(e.area&&current.crop&&!current.custom){
      const [x,y,w,h]=current.crop;
      if(w===e.area.cols&&h===e.area.rows){
        current.suggestion=[x,y,e.area.width,e.area.height];
        notify(cropAdvice,true);
        return;
      }
    }
    notify(e.message,true);
  }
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
    const active=row.querySelector('.sign.lit')?.dataset.i;
    if(!words?.length){text.textContent='…';gaps=true}
    for(const word of words??[]){
      const token=document.createElement('span');
      const uncertain=word.withheld||word.indices.some(j=>/^N\(/i.test(signs[j])||signs[j]==='<unk>');
      if(uncertain)gaps=true;
      token.textContent=uncertain?'…':word.text;
      if(!uncertain)labelWord(token,view.lines[i].signs,word.indices);
      token.dataset.slots=word.indices.join(' ');
      if(active!==undefined&&word.indices.includes(Number(active)))token.classList.add('lit');
      if(text.childElementCount)text.append(' ');
      text.append(token);
    }
    row.prepend(text);
  }
  wordStatus.textContent=gaps?'… marks a word without a reliable reading.':'';
  suggest.textContent='Hide words';
  copyWords.hidden=false;
}
suggest.onclick=()=>{
  const reading=current?.reading;
  if(!reading)return;
  if(pending){
    reset();
    suggest.textContent='Retry words';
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
  void findWords(reading);
};
// A worker may return from cache before the browser has painted the signs.
// A hidden document has no paint to wait for, including when the tab changes mid-frame.
function signsPainted(){
  if(document.hidden)return;
  return new Promise(resolve=>{
    let frame=requestAnimationFrame(()=>{frame=requestAnimationFrame(done)});
    function done(){
      cancelAnimationFrame(frame);
      document.removeEventListener('visibilitychange',done);
      resolve();
    }
    document.addEventListener('visibilitychange',done);
  });
}
async function findWords(reading,automatic=false){
  const id=pending=Symbol();
  suggest.textContent='Cancel words';
  wordStatus.textContent='';
  progress('Reading words…');
  try{
    if(automatic){
      await signsPainted();
      if(id!==pending)return;
    }
    const {words}=await step('words');
    if(id!==pending)return;
    if(!Array.isArray(words)||words.length!==reading.lines.length)throw Error();
    reading.words=words;
    displayWords(reading);
    if(result.contains(document.activeElement))revealBelowPhoto(document.activeElement,caption);
  }catch{
    if(id!==pending)return;
    suggest.textContent='Retry words';
    wordStatus.textContent='Could not suggest words. Check your connection or try another surface.';
  }finally{if(id===pending)reset()}
}
copyWords.onclick=async()=>{
  const text=[...result.children].map(li=>li.querySelector('.words')?.textContent??'').join('\n');
  try{
    await navigator.clipboard.writeText(text);
    notify('Suggested words copied.');
  }catch{notify('Select and copy the words manually.')}
};
