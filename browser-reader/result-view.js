// The result of one reading: lines of signs linked to approximate places on the photograph.
// readingView is the only place that reads the worker's face result; everything else uses its view.
const SVG='http://www.w3.org/2000/svg';

// The Explorer viewer's confidence classes and legend words (website/src/lib/confidence.ts).
export const CLASSES=[
  {key:'c4',min:.95,label:'95% or more'},
  {key:'c3',min:.9,label:'90–95%'},
  {key:'c2',min:.8,label:'80–90%'},
  {key:'c1',min:0,label:'under 80%'}
];
export const confidenceClass=p=>CLASSES.find(c=>p>=c.min);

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
    const ps=sameLength(result.confidence?.[i],tokens.length)?result.confidence[i]:[];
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

// A context strip can overlap several rows and be shifted inward at the edge of
// the photo. Use the same row center for the selection and the visual highlight.
function rowCenter(line){
  const ys=line.signs.filter(s=>s.point).map(s=>s.point[1]).sort((a,b)=>a-b);
  return ys.length ? (ys[(ys.length-1)>>1]+ys[ys.length>>1])/2 : (line.band[1]+line.band[3])/2;
}

/** Prefer a nearby sign. Between signs, choose the closest row inside the context strips. */
export function markAt(view,x,y,radius){
  let best=null,dist=radius*radius;
  for(const line of view.lines)line.signs.forEach((s,j)=>{
    if(!s.point)return;
    const d=(s.point[0]-x)**2+(s.point[1]-y)**2;
    if(d<=dist){dist=d;best={line:line.n,sign:j}}
  });
  if(best)return best;
  let nearest=Infinity;
  for(const line of view.lines){
    const b=line.band;
    if(!b||x<b[0]||x>b[2]||y<b[1]||y>b[3])continue;
    const distance=Math.abs(y-rowCenter(line));
    if(distance<nearest){nearest=distance;best={line:line.n,sign:null}}
  }
  return best;
}

export function describe(view,target){
  const line=view.lines[target.line-1];
  if(target.sign===null){
    const n=line.signs.length;
    return 'Line '+line.n+' · '+n+(n===1?' sign':' signs')+(line.band?'':' · no location');
  }
  const s=line.signs[target.sign];
  return 'Line '+line.n+' · sign '+(target.sign+1)+' of '+line.signs.length+' · '+s.text+
    ' · '+(s.cls?'confidence '+s.cls.label:'confidence unavailable')+(s.point?'':' · no location');
}

function signLabel(line,s,j){
  const name=s.token==='<unk>'?'x, unidentified sign':s.text;
  return name+', line '+line.n+' sign '+(j+1)+' of '+line.signs.length+', '+
    (s.cls?'confidence '+s.cls.label:'confidence unavailable')+(s.point?'':', no location');
}

function svgEl(doc,name,attrs){
  const e=doc.createElementNS(SVG,name);
  for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));
  return e;
}

/** Fills LIST with the lines, LEGEND with the class counts, and returns the photo overlay (null without locations). */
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
  if(!view.located)return null;
  const {width:w,height:h}=view;
  const svg=svgEl(doc,'svg',{class:'overlay',viewBox:'0 0 '+w+' '+h,preserveAspectRatio:'none','aria-hidden':'true'});
  const r=Math.max(w,h)/75;
  const fade=svgEl(doc,'linearGradient',{id:'reader-row',x1:0,y1:0,x2:0,y2:1});
  for(const [offset,opacity] of [[0,0],[.5,.24],[1,0]]){
    fade.append(svgEl(doc,'stop',{offset,'stop-color':'white','stop-opacity':opacity}));
  }
  svg.append(fade);
  for(const line of view.lines){
    if(line.band){
      const [l,t,rt,b]=line.band;
      svg.append(svgEl(doc,'rect',{class:'band','data-line':line.n,x:l,y:rowCenter(line)-(b-t)/2,width:rt-l,height:b-t}));
    }
  }
  for(const line of view.lines)line.signs.forEach((s,j)=>{
    if(!s.point)return;
    const g=svgEl(doc,'g',{class:'mark '+(s.cls?s.cls.key:'unscored'),'data-line':line.n,'data-i':j});
    g.append(
      svgEl(doc,'circle',{class:'halo',cx:s.point[0],cy:s.point[1],r:r*2.6}),
      svgEl(doc,'circle',{class:'dot',cx:s.point[0],cy:s.point[1],r})
    );
    svg.append(g);
  });
  return svg;
}

// Surface choices and a wrapped caption change how much space the sticky photo takes.
export function revealBelowPhoto(b,caption){
  const panel=caption.closest('.input'),win=caption.ownerDocument.defaultView;
  if(!b||!panel||win.getComputedStyle(panel).position!=='sticky')return;
  const box=b.getBoundingClientRect(),top=panel.getBoundingClientRect().bottom+8,bottom=win.innerHeight-8;
  const words=b.closest('li')?.querySelector('.words:not([hidden])');
  const start=words?.getBoundingClientRect().top??box.top;
  // Keep the whole suggestion with its signs if it fits. Otherwise prioritize the focused sign.
  const first=box.bottom-start<=bottom-top?start:box.top;
  const dy=first<top?first-top:Math.max(0,box.bottom-bottom);
  if(dy)win.scrollBy({top:dy,behavior:'instant'});
}

/** Links the lines in LIST with the marks in SVG (may be null) both ways; CAPTION describes the selection. */
export function linkReading(view,{list,svg,caption}){
  let selected=null;
  const hint=view.located?'Choose a sign or a line on the photograph or in the list. Arrow keys move between signs.':'';
  const same=(a,b)=>a&&b&&a.line===b.line&&a.sign===b.sign;
  function light(target){
    for(const e of list.querySelectorAll('.lit'))e.classList.remove('lit');
    for(const e of list.querySelectorAll('[aria-pressed="true"]'))e.setAttribute('aria-pressed','false');
    for(const e of list.querySelectorAll('li[aria-current]'))e.removeAttribute('aria-current');
    // A chosen sign is a pressed button; a chosen line is the current item of the list.
    if(selected?.sign===null)list.querySelector('li[data-line="'+selected.line+'"]')?.setAttribute('aria-current','true');
    else if(selected)list.querySelector('.sign[data-line="'+selected.line+'"][data-i="'+selected.sign+'"]')?.setAttribute('aria-pressed','true');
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
    else list.querySelector('.sign[data-line="'+target.line+'"][data-i="'+target.sign+'"]')?.classList.add('lit');
    if(svg){
      svg.querySelector('.band[data-line="'+target.line+'"]')?.classList.add('lit');
      for(const m of svg.querySelectorAll('.mark[data-line="'+target.line+'"]')){
        if(target.sign===null||Number(m.dataset.i)===target.sign)m.classList.add('lit');
      }
    }
  }
  // After clearing a choice, the focused sign stays lit.
  const focused=()=>{const b=list.ownerDocument.activeElement;return list.contains(b)&&b.matches('.sign')?targetOf(b):null};
  const restore=()=>light(focused()??selected);
  function choose(target){
    selected=same(selected,target)?null:target;
    light(selected??focused());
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
    revealBelowPhoto(b,caption);
  }
  list.onclick=e=>{
    const b=chip(e);
    if(b)choose(targetOf(b));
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
    const at=e=>{
      const box=svg.getBoundingClientRect();
      if(!box.width||!box.height)return null;
      const scale=view.width/box.width;
      // About a fingertip: an approximate location is easier to hit than a precise one.
      return markAt(view,(e.clientX-box.left)*scale,(e.clientY-box.top)*(view.height/box.height),22*scale);
    };
    svg.onpointermove=e=>{if(e.pointerType!=='touch')light(at(e)??selected)};
    svg.onpointerleave=restore;
    svg.onclick=e=>{
      const target=at(e);
      if(target)choose(target);
      else{selected=null;light(null)}
      // Keep keyboard users where the list would continue.
      const b=target&&target.sign!==null&&list.querySelector('.sign[data-line="'+target.line+'"][data-i="'+target.sign+'"]');
      if(b)stop(b);
      if(selected)revealBelowPhoto(b||list.querySelector('li[aria-current] .sign'),caption);
    };
  }
  light(null);
  return {selected:()=>selected,light};
}
