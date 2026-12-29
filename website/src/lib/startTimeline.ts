import {drawLabels} from "./timelineLabels";
import type { Group, Entry } from "./timeline";

const outcomes={positive:"Improved",negative:"Setback",mixed:"Tradeoff",inconclusive:"Inconclusive"};
function rank(f:Entry,turn?:string){return f.id===turn?2:Number(!!f.outcome);}
function anchor(entry:Entry){
  const a=document.createElement("a");
  a.href=entry.href;
  const id=document.createElement("span");
  id.textContent=entry.id;
  if(entry.outcome){
    const label=document.createElement("i");
    label.textContent=outcomes[entry.outcome];
    id.append(label);
  }
  a.append(id,entry.title);
  return a;
}

export function startTimeline(root:HTMLElement) {
  const data=JSON.parse(root.querySelector("[data-groups]")!.textContent) as Group[];
  const cells=Array.from(root.querySelectorAll<HTMLButtonElement>("[data-cell]"));
  const turns=root.querySelectorAll<HTMLButtonElement>("[data-jump]");
  const pan=root.querySelector<HTMLElement>(".map-pan")!;
  const links=root.querySelector<SVGSVGElement>("svg")!;
  const entries=new Map(data.flatMap(group=>group.items.map(f=>[f.id,f] as const)));
  const positions=new Map(data.flatMap((group,i)=>group.items.map(f=>[f.id,i] as const)));
  let current=0;
  const near=new Map<HTMLButtonElement,Entry>();
  const graph=root.querySelector<HTMLElement>(".lattice")!;
  const before=root.querySelector<HTMLButtonElement>("[data-prev]")!;
  const after=root.querySelector<HTMLButtonElement>("[data-next]")!;
  const trace=(source:HTMLElement,target:HTMLElement,background=false)=>{
    const x=source.offsetLeft+source.offsetWidth/2;
    const y=source.offsetTop+source.offsetHeight/2;
    const tx=target.offsetLeft+target.offsetWidth/2;
    const ty=target.offsetTop+target.offsetHeight/2;
    const middle=(x+tx)/2+(tx===x?25:0);
    const lift=ty===y?Math.min(33,Math.abs(x-tx)*.28):0;
    const path=document.createElementNS("http://www.w3.org/2000/svg","path");
    path.setAttribute("d",["M",x,y,"C",middle,y-lift,middle,ty-lift,tx,ty].join(" "));
    if(background)path.classList.add("thread");
    links.append(path);
  };
  const threads=data.map((g,i)=>{
    const references=g.items.flatMap(f=>f.related.map(key=>positions.get(key)));
    return [...new Set(references)].filter((j):j is number=>j!==undefined && i!==j && data[j]!.topic===g.topic)
      .sort((a,b)=>Math.abs(i-a)-Math.abs(i-b)).slice(0,2);
  });
  function connect(){
    links.replaceChildren();
    const source=cells[current]!;
    for(const [i,row] of threads.entries()){
      for(const j of row)if(i!==current && j!==current && (i<j || !threads[j]!.includes(i)))trace(cells[i]!,cells[j]!,true);
    }
    for(const point of near.keys())trace(source,point);
    drawLabels(graph,cells,source,near,id=>{select(positions.get(id)!,id);});
  }
  root.querySelector<HTMLInputElement>(".labels-toggle input")!.onchange=connect;
  before.onclick=()=>{select(current-1);};
  after.onclick=()=>{select(current+1);};
  function describe(i:number,first:Entry,turn?:string){
    before.disabled=i===0;
    after.disabled=i===data.length-1;
    const point=cells[i]!;
    root.querySelector("[data-place]")!.textContent=point.getAttribute("aria-label");
    const paragraph=root.querySelector<HTMLElement>("[data-summary]")!;
    paragraph.textContent=first.summary ?? "";
    paragraph.hidden=!first.summary || !!turn;
    point.dataset.ref=first.id;
    point.dataset.title=first.title;
  }
  function highlight(first:Entry,turn?:string){
    for(const b of turns)b.setAttribute("aria-pressed",String(b.dataset.jump===turn));
    for(const story of root.querySelectorAll<HTMLElement>("[data-story]"))story.hidden=story.dataset.story!==turn;
    const selected=root.querySelector<HTMLElement>("[data-selected-story]")!;
    selected.hidden=!!turn;
    if(!turn){
      const heading=document.createElement("h3");
      heading.textContent=first.title;
      const link=document.createElement("a");
      selected.replaceChildren(heading,link);
      link.href=first.href;
      link.textContent=first.topic+" · "+first.id+" →";
    }
  }
  function branchLinks(first:Entry){
    const refs=new Set(first.related);
    for(const entry of entries.values()) if(entry.related.includes(first.id)) refs.add(entry.id);
    const related=[...refs].filter(key=>entries.has(key)&&key!==first.id);
    // One mark per day and topic. Attach its first related finding to the line;
    // every related finding remains accessible in the list underneath.
    near.clear();
    for(const key of related){
      const point=cells[positions.get(key)!]!;
      if(point!==cells[current] && !near.has(point)) near.set(point,entries.get(key)!);
    }
    return related;
  }
  function select(i:number,id?:string){
    current=i;
    const items=data[i]!.items.slice();
    const primary=id ?? Array.from(turns).find(b=>positions.get(b.dataset.jump!)===i)?.dataset.jump;
    items.sort((a,b)=>rank(b,primary)-rank(a,primary));
    const first=items[0]!;
    const turn=Array.from(turns).find(b=>b.dataset.jump===first.id)?.dataset.jump;
    describe(i,first,turn);
    highlight(first,turn);
    const related=branchLinks(first);
    for(const [j,b] of cells.entries()){
      b.setAttribute("aria-pressed",String(j===i));
      b.classList.toggle("near",near.has(b));
      b.tabIndex=j===i?0:-1;
      b.title=b.getAttribute("aria-label")!+" · "+(near.get(b)?.title ?? b.dataset.title!);
    }
    showLinks(items,related,turn);
    const point=cells[i]!;
    if(point.offsetLeft<pan.scrollLeft || point.offsetLeft+point.offsetWidth>pan.scrollLeft+pan.clientWidth){
      pan.scrollLeft=point.offsetLeft-pan.clientWidth/2;
    }
    connect();
  }
  function showLinks(items:Entry[],related:string[],turn:string|undefined){
    const box=root.querySelector<HTMLElement>(".evidence")!;
    box.querySelector("h3")!.textContent=items[0]!.title;
    const list=box.querySelector<HTMLElement>(".results")!;
    if(turn && items.length>1){
      const more=document.createElement("details");
      const heading=document.createElement("summary");
      heading.textContent="More that day ("+String(items.length-1)+")";
      more.append(heading,...items.slice(1).map(anchor));
      list.replaceChildren(anchor(items[0]!),more);
    }else list.replaceChildren(...items.map(anchor));
    const link=list.querySelector("a")!;
    link.lastChild!.textContent="Read finding →";
    link.setAttribute("aria-label",items[0]!.id+" "+items[0]!.title);
    list.scrollTop=0;
    const peers=box.querySelector<HTMLElement>(".peers")!;
    peers.hidden=related.length===0;
    const other=peers.querySelector("div")!;
    other.replaceChildren(...related.map(key=>anchor(entries.get(key)!)));
    other.scrollTop=0;
  }
  for(const [i,b] of cells.entries()){
    b.onclick=event=>{
      const symbol=event.target instanceof HTMLElement ? event.target.dataset.symbol : undefined;
      const chosen=data[i]!.items.find(f=>(f.outcome ?? "archive")===symbol);
      select(i,chosen?.id ?? near.get(b)?.id);
    };
    b.onkeydown=e=>{
      const step:Record<string,number>={ArrowLeft:-1,ArrowRight:1,ArrowUp:-1,ArrowDown:1};
      if(!step[e.key])return;
      e.preventDefault();
      const row=e.key==="ArrowLeft"||e.key==="ArrowRight";
      const candidates=cells.filter(c=>row?c.offsetTop===b.offsetTop:c.offsetLeft===b.offsetLeft);
      candidates.sort((a,b)=>row?a.offsetLeft-b.offsetLeft:a.offsetTop-b.offsetTop);
      const next=candidates[candidates.indexOf(b)+step[e.key]!];
      if(next){select(cells.indexOf(next));next.focus({preventScroll:true});next.scrollIntoView({block:"nearest",inline:"nearest"});}
    };
  }
  for(const b of turns){
    const i=positions.get(b.dataset.jump!);
    if(i===undefined)throw new Error("Unknown milestone");
    b.onclick=()=>{select(i,b.dataset.jump);};
  }
  const back=root.querySelector<HTMLButtonElement>("[data-back]")!;
  const forward=root.querySelector<HTMLButtonElement>("[data-forward]")!;
  function scrollState(){
    back.disabled=pan.scrollLeft<=1;
    forward.disabled=pan.scrollLeft+pan.clientWidth>=pan.scrollWidth-1;
    back.parentElement!.hidden=pan.scrollWidth<=pan.clientWidth+1;
  }
  back.onclick=()=>{pan.scrollLeft-=pan.clientWidth*0.8;};
  forward.onclick=()=>{pan.scrollLeft+=pan.clientWidth*0.8;};
  pan.onscroll=scrollState;
  new ResizeObserver(()=>{scrollState();connect();}).observe(pan);

  // Returning from the archive rebuilds this chart. Keep the place on the
  // referring history entry so exploring the chart never adds Back steps.
  interface Place {selected:string;date:string;topic:string;href:string;area:string;expanded:boolean;left:number}
  root.addEventListener("click",event=>{
    const link=event.target instanceof Element ? event.target.closest("a") : null;
    if(!link || event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const {date,topic}=data[current]!;
    const timeline:Place={
      selected:cells[current]!.dataset.ref!,date,topic,href:link.getAttribute("href")!,
      area:link.closest(".peers")?"peers":link.closest(".reading")?"reading":"results",
      expanded:!!root.querySelector(".results details[open]"),left:pan.scrollLeft,
    };
    history.replaceState({...history.state as object,timeline},"");
  });
  function restore(){
    const place=(history.state as {timeline?:Place}|null)?.timeline;
    if(!place) return false;
    const i=data.findIndex(group=>group.date===place.date && group.topic===place.topic);
    if(i<0) return false;
    select(i,place.selected);
    pan.scrollLeft=place.left;
    const details=root.querySelector<HTMLDetailsElement>(".results details");
    if(details) details.open=place.expanded;
    const area=place.area==="peers"?".peers a":place.area==="reading"?".reading a":".results a";
    const link=Array.from(root.querySelectorAll<HTMLAnchorElement>(area))
      .find(a=>a.getAttribute("href")===place.href && a.getClientRects().length);
    if(link){
      link.focus({preventScroll:true});
      requestAnimationFrame(()=>{
        if(document.activeElement!==link)return;
        link.scrollIntoView({block:"nearest"});
        // Keep both ends of the navigation visible when they fit on a phone.
        // Use whatever margin is left (up to 6px) so a span that only just fits still shows both.
        const top=cells[i]!.getBoundingClientRect().top;
        const bottom=link.getBoundingClientRect().bottom;
        const room=window.innerHeight-(bottom-top);
        if(top<0 && room>=0)window.scrollBy({top:top-Math.min(6,room/2),behavior:"instant"});
      });
    }
    return true;
  }
  window.addEventListener("popstate",restore);
  window.addEventListener("pageshow",restore);
  if(!restore()) select(positions.get("L-0022") ?? 0,"L-0022");
}
