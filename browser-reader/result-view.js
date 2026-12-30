// The result of one reading: lines of signs linked to approximate places on the photograph.
// readingView is the only place that reads the worker's face result; everything else uses its view.
// The photograph, its marks, zoom and line navigation are the Explorer tablet page's shared photo panel
// (photo-panel.js, bundled from website/src/client by build-photo.mjs); this module adapts a reading to it.
import {
  CONFIDENCE_CLASSES,applyLayers,confidenceClass,drawOverlay,lightMarks,lineBounds,lineNavigation,markSigns,onHover,
  onMarkClick,photoMark,photoView
} from './photo-panel.js';

// The Explorer viewer's confidence classes and legend words (website/src/lib/confidence.ts).
export const CLASSES=CONFIDENCE_CLASSES;
export {confidenceClass};

// A sign score cannot measure whether a word boundary or reading is correct.
export function labelWord(token,signs,indices){
  const scores=indices.map(i=>signs[i]?.p);
  token.title=scores.length&&scores.every(Number.isFinite)
    ?'Lowest sign confidence '+Math.round(100*Math.min(...scores))+'%'
    :'Sign confidence unavailable';
  token.setAttribute('role','group');
  token.setAttribute('aria-label',token.textContent+', '+token.title);
}

export const signText=token=>token==='<unk>'?'x':token;
export const lineText=tokens=>tokens.map(signText).join(' ')||'—';

const finite=v=>typeof v==='number'&&Number.isFinite(v);
const sameLength=(a,n)=>Array.isArray(a)&&a.length===n;

/** The face result as lines of signs, each with its confidence class and approximate location, or null where unknown. */
export function readingView(result){
  const {width:w,height:h}=result;
  const sized=finite(w)&&finite(h)&&w>0&&h>0;
  const lines=result.lines.map((tokens,i)=>{
    // A list that does not match its line's signs cannot be assigned to them.
    const ps=sameLength(result.signP?.[i],tokens.length)?result.signP[i]:[];
    const points=sized&&sameLength(result.points?.[i],tokens.length)?result.points[i]:[];
    const signs=tokens.map((token,j)=>{
      const p=finite(ps[j])&&ps[j]>=0&&ps[j]<=1?ps[j]:null;
      const pt=points[j];
      const point=Array.isArray(pt)&&finite(pt[0])&&finite(pt[1])&&pt[0]>=0&&pt[1]>=0&&pt[0]<=w&&pt[1]<=h?[pt[0],pt[1]]:null;
      return {token,text:signText(token),p,cls:p===null?null:confidenceClass(p),point};
    });
    const b=sized?result.bounds?.[i]:null;
    let band=null;
    if(sameLength(b,4)&&b.every(finite)){
      const l=Math.max(0,b[0]),t=Math.max(0,b[1]),r=Math.min(w,b[2]),btm=Math.min(h,b[3]);
      if(l<r&&t<btm)band=[l,t,r,btm];
    }
    return {n:i+1,text:lineText(tokens),signs,band};
  });
  const located=lines.some(l=>l.band||l.signs.some(s=>s.point));
  return {lines,width:sized?w:null,height:sized?h:null,located};
}

export function describe(view,target){
  const line=view.lines[target.line-1];
  if(target.sign===null){
    const n=line.signs.length;
    return 'Line '+line.n+' · '+n+(n===1?' sign':' signs')+(line.band?'':' · no location');
  }
  const s=line.signs[target.sign];
  return 'Line '+line.n+' · sign '+(target.sign+1)+' of '+line.signs.length+' · '+s.text+
    ' · '+(s.cls?'reading confidence '+s.cls.label:'reading confidence unavailable')+(s.point?'':' · no location');
}

function signLabel(line,s,j){
  const name=s.token==='<unk>'?'x, unidentified sign':s.text;
  return name+', line '+line.n+' sign '+(j+1)+' of '+line.signs.length+', '+
    (s.cls?'reading confidence '+s.cls.label:'reading confidence unavailable')+(s.point?'':', no location');
}

/** Fills LIST with the lines and LEGEND with the class counts. */
export function renderReading(view,{list,legend}){
  const doc=list.ownerDocument;
  list.replaceChildren();
  let first=true;
  for(const line of view.lines){
    const li=doc.createElement('li');
    li.dataset.line=line.n;
    if(!line.signs.length){
      li.append(line.text);
      li.setAttribute('aria-label','Line '+line.n+', no signs');
    }
    line.signs.forEach((s,j)=>{
      const b=doc.createElement('button');
      b.type='button';
      b.className='sign'+(s.cls?' '+s.cls.key:' unscored')+(s.point?'':' unplaced');
      b.dataset.line=line.n;
      b.dataset.i=j;
      b.tabIndex=first?0:-1;
      first=false;
      b.textContent=s.text;
      b.setAttribute('aria-label',signLabel(line,s,j));
      b.setAttribute('aria-pressed','false');
      li.append(b);
      // A space keeps selected text in reading order.
      if(j<line.signs.length-1)li.append(' ');
    });
    list.append(li);
  }
  const all=view.lines.flatMap(l=>l.signs);
  const scored=all.filter(s=>s.cls);
  legend.replaceChildren();
  legend.hidden=!scored.length;
  if(scored.length){
    const title=doc.createElement('span');
    title.className='legend-title';
    title.textContent='Sign confidence';
    const ul=doc.createElement('ul');
    for(const c of CLASSES){
      const li=doc.createElement('li');
      li.className=c.key;
      const sw=doc.createElement('span');
      sw.className='swatch';
      sw.setAttribute('aria-hidden','true');
      const count=doc.createElement('span');
      count.className='count';
      const n=scored.filter(s=>s.cls===c).length;
      count.textContent=String(n);
      li.append(sw,c.label+' ',count);
      li.setAttribute('aria-label',c.label+': '+n+(n===1?' sign':' signs'));
      ul.append(li);
    }
    legend.append(title,ul);
  }
}

/** The shared overlay's lines: each line's located signs, in the pixels of the reading, with their text indices. */
export function overlayLines(view){
  return view.lines.map(line=>{
    const signs=[],xs=[],ys=[],ps=[];
    line.signs.forEach((s,j)=>{
      if(!s.point)return;
      signs.push(j);xs.push(s.point[0]);ys.push(s.point[1]);ps.push(s.p);
    });
    return {line:line.n,xs,ys,ps,signs};
  }).filter(l=>l.xs.length);
}

/** Where "Zoom to line" goes for each located line, in photo pixels: around its signs, else its region. */
export function lineRegions(view,natural,[sx,sy]){
  const regions=new Map();
  for(const line of view.lines){
    const points=line.signs.filter(s=>s.point).map(s=>[s.point[0]*sx,s.point[1]*sy]);
    const b=line.band;
    const region=lineBounds(points,natural)??(b&&{x:(b[0]+b[2])/2*sx,y:(b[1]+b[3])/2*sy,width:(b[2]-b[0])*sx,height:(b[3]-b[1])*sy});
    if(region)regions.set(line.n,region);
  }
  return regions;
}

/** Shows the decoded PHOTO in FIG's shared panel with the reading's marks. FIG holds the panel's controls and stage. */
export function mountPhoto(view,{fig,photo}){
  const doc=fig.ownerDocument,stage=fig.querySelector('.stage');
  const natural=[photo.naturalWidth,photo.naturalHeight],scale=[natural[0]/view.width,natural[1]/view.height];
  // As the tablet page reserves the photo's box (src/client/photo.ts).
  stage.style.aspectRatio=natural[0]+' / '+natural[1];
  stage.style.setProperty('--ar',String(natural[0]/natural[1]));
  stage.dataset.sized='';
  const pv=photoView(fig,photo);
  const svg=drawOverlay(doc,natural,scale,overlayLines(view),[],(line,i)=>view.lines[line-1].signs[i].text);
  pv.plane.append(svg);
  const layers=fig.querySelector('[data-layers]');
  layers.disabled=false;
  layers.hidden=false;
  for(const box of layers.querySelectorAll('[data-layer="confidence"]'))box.disabled=!view.lines.some(l=>l.signs.some(s=>s.cls));
  applyLayers(fig);
  // Pinning the panel on phones resizes the stage without a window resize.
  let size=null;
  const resized=new doc.defaultView.ResizeObserver(()=>{
    const next=stage.offsetWidth+'x'+stage.offsetHeight;
    if(size!==null&&next!==size)pv.refit();
    size=next;
  });
  resized.observe(stage);
  return {fig,stage,view:pv,svg,regions:lineRegions(view,natural,scale),dispose(){resized.disconnect();pv.dispose()}};
}

// Surface choices and a wrapped caption change how much space the sticky photo takes.
export function revealBelowPhoto(b,caption){
  const panel=caption.closest('.input'),win=caption.ownerDocument.defaultView;
  if(!b||!panel||win.getComputedStyle(panel).position!=='sticky')return;
  // Pinch zoom can reduce the visible page without changing innerHeight.
  const viewport=win.visualViewport,offset=viewport?.offsetTop??0;
  const box=b.getBoundingClientRect(),photo=panel.getBoundingClientRect();
  // Only a photograph stacked above the reading can cover its first visible lines.
  const top=(box.left>=photo.right?offset:Math.max(offset,photo.bottom))+8;
  const bottom=offset+(viewport?.height??win.innerHeight)-8;
  const words=b.closest('li')?.querySelector('.words:not([hidden])');
  const start=words?.getBoundingClientRect().top??box.top;
  // Keep the whole suggestion with its signs if it fits. Otherwise prioritize the focused sign.
  const first=box.bottom-start<=bottom-top?start:box.top;
  const dy=first<top?first-top:Math.max(0,box.bottom-bottom);
  if(dy)win.scrollBy({top:dy,behavior:'instant'});
}

/** Links the lines in LIST with the PHOTO panel's marks (from mountPhoto; null without one) both ways; CAPTION
 * describes the selection. SELECTED carries a choice made before the photo was ready. */
export function linkReading(view,{list,photo,caption,selected:initial=null}){
  let selected=null;
  const svg=photo?.svg??null;
  const hint=view.located?'Choose a sign or a line on the photograph or in the list. Arrow keys move between signs.':'';
  const same=(a,b)=>a&&b&&a.line===b.line&&a.sign===b.sign;
  const chipOf=t=>list.querySelector('.sign[data-line="'+t.line+'"][data-i="'+t.sign+'"]');
  function light(target){
    for(const e of list.querySelectorAll('.lit'))e.classList.remove('lit');
    for(const e of list.querySelectorAll('[aria-pressed="true"]'))e.setAttribute('aria-pressed','false');
    for(const e of list.querySelectorAll('li[aria-current]'))e.removeAttribute('aria-current');
    // A chosen sign is a pressed button; a chosen line is the current item of the list.
    if(selected?.sign===null)list.querySelector('li[data-line="'+selected.line+'"]')?.setAttribute('aria-current','true');
    else if(selected)chipOf(selected)?.setAttribute('aria-pressed','true');
    if(svg){
      for(const e of svg.querySelectorAll('.lit'))e.classList.remove('lit');
      svg.classList.toggle('focused',Boolean(target));
    }
    caption.textContent=target?describe(view,target):hint;
    if(!target)return;
    const row=list.querySelector('li[data-line="'+target.line+'"]');
    if(target.sign!==null){
      for(const word of row?.querySelectorAll('[data-slots~="'+target.sign+'"]')??[])word.classList.add('lit');
    }
    if(target.sign===null)row?.classList.add('lit');
    else chipOf(target)?.classList.add('lit');
    if(svg)lightMarks(svg,target.line,target.sign===null?null:[target.sign]);
  }
  // The photo follows a chosen line or sign as on the tablet page: the line toolbar moves to it, a zoomed photo pans
  // to it, and the line strip follows it.
  const rows=photo?[...photo.regions.keys()]:[];
  function follow(target,zoom=false){
    const region=photo?.regions.get(target.line);
    if(!region)return;
    photo.view.select(region,zoom);
    nav.at(rows.indexOf(target.line));
  }
  const nav=photo&&rows.length?lineNavigation(photo.fig,rows.length,(index,source)=>{
    // As on the tablet page, zooming to the line keeps a chosen sign.
    const target=source==='zoom'&&selected?.line===rows[index]?selected:{line:rows[index],sign:null};
    selected=target;
    light(target);
    follow(target,source==='zoom');
    // Keep keyboard users where the list would continue, and the line in view below a pinned photo.
    const b=list.querySelector('.sign[data-line="'+target.line+'"]');
    if(b){stop(b);revealBelowPhoto(b,caption)}
  }):null;
  if(!nav)photo?.fig.querySelector('[data-lines]')?.setAttribute('hidden','');
  // After clearing a choice, the focused sign stays lit.
  const focused=()=>{const b=list.ownerDocument.activeElement;return list.contains(b)&&b.matches('.sign')?targetOf(b):null};
  const restore=()=>light(focused()??selected);
  function choose(target){
    selected=same(selected,target)?null:target;
    light(selected??focused());
    if(selected)follow(selected);
  }
  const chip=e=>e.target.closest?.('.sign');
  const targetOf=b=>({line:Number(b.dataset.line),sign:Number(b.dataset.i)});
  function stop(b){
    for(const c of list.querySelectorAll('.sign[tabindex="0"]'))c.tabIndex=-1;
    b.tabIndex=0;
  }
  function focusSign(e){
    const b=e.currentTarget;
    stop(b);
    light(targetOf(b));
    follow(targetOf(b));
    revealBelowPhoto(b,caption);
  }
  list.onclick=e=>{
    const b=chip(e);
    if(!b)return;
    choose(targetOf(b));
    // iOS Safari does not focus a tapped button, so a tap reveals the sign itself.
    revealBelowPhoto(b,caption);
  };
  const blurSign=e=>{if(!list.contains(e.relatedTarget))light(selected)};
  for(const b of list.querySelectorAll('.sign')){
    b.onfocus=focusSign;
    b.onblur=blurSign;
  }
  // Scrolling to keyboard focus can move a different sign under a stationary pointer.
  list.onpointermove=e=>{
    if(e.pointerType==='touch')return;
    const b=chip(e);
    const row=e.target.closest?.('li');
    if((b??row)?.classList.contains('lit'))return;
    if(b)light(targetOf(b));
    else if(row?.querySelector('.sign'))light({line:Number(row.dataset.line),sign:null});
  };
  list.onpointerleave=e=>{if(e.pointerType!=='touch')restore()};
  list.onkeydown=e=>{
    const b=chip(e);
    if(!b)return;
    if(e.key==='Escape'){selected=null;light(targetOf(b));return}
    const rows=[...list.querySelectorAll('li')].filter(li=>li.querySelector('.sign'));
    const row=b.closest('li'),signs=[...row.querySelectorAll('.sign')],i=signs.indexOf(b),k=rows.indexOf(row);
    let next;
    if(e.key==='ArrowRight')next=signs[i+1];
    else if(e.key==='ArrowLeft')next=signs[i-1];
    else if(e.key==='Home')next=signs[0];
    else if(e.key==='End')next=signs.at(-1);
    else if(e.key==='ArrowDown'||e.key==='ArrowUp'){
      const other=rows[k+(e.key==='ArrowDown'?1:-1)];
      if(other){const s=other.querySelectorAll('.sign');next=s[Math.min(i,s.length-1)]}
    }else return;
    e.preventDefault();
    if(next)next.focus();
  };
  if(svg){
    // A mark is a sign; a trace away from its marks is the whole line (photo-marks.ts, as on the tablet page).
    const targetOfMark=mark=>({line:Number(mark.dataset.line),sign:markSigns(mark)?.[0]??null});
    onHover(svg,photoMark,mark=>light(mark?targetOfMark(mark):focused()??selected),restore);
    onMarkClick(photo.view.plane,mark=>{
      const target=targetOfMark(mark);
      selected=target;
      light(target);
      follow(target);
      const b=target.sign!==null&&chipOf(target);
      if(b)stop(b);
      revealBelowPhoto(b||list.querySelector('li[aria-current] .sign'),caption);
    });
  }
  selected=initial;
  light(selected??focused());
  if(selected)follow(selected);
  return {selected:()=>selected,light};
}
