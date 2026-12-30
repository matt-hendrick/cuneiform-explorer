import assert from 'node:assert/strict';
import test from 'node:test';
import {Window} from 'happy-dom';
import {confidenceClass,labelWord,lineRegions,linkReading,mountPhoto,overlayLines,readingView,renderReading,revealBelowPhoto} from '../result-view.js';
import {photoToolsHtml} from '../photo-panel.js';

// The face result as the worker returns it, with geometry in the pixels of the displayed photo.
const face=()=>({
  lines:[['A','<unk>','DU'],[],['KA']],
  signP:[[.97,.5,.85],[],[.92]],
  cell:1,gridWidth:4,score:-1,
  width:400,height:300,
  points:[[[50,40],[100,42],null],[],[[60,200]]],
  bounds:[[30,20,200,60],null,[40,180,120,220]]
});

// The shared photo panel (photo-panel.js) uses the page's globals, as in a browser.
function page(result,{photo=true}={}){
  const win=new Window(),{document}=win;
  for(const name of ['window','document','localStorage','Element','PointerEvent','MouseEvent','SVGElement','SVGCircleElement'])globalThis[name]=name==='window'?win:win[name];
  // happy-dom does no layout: the mark under a tap is the tapped element, and the stage never resizes.
  win.ResizeObserver??=class{observe(){}disconnect(){}};
  document.elementsFromPoint=()=>[];
  document.body.innerHTML='<section class="input" data-photo>'+photoToolsHtml(['dots','paths','confidence'],false)+
    '<div class="stage"></div><p id="caption"></p></section><ol id="result"></ol><div id="legend"></div>';
  const fig=document.querySelector('.input'),list=document.getElementById('result'),legend=document.getElementById('legend'),caption=document.getElementById('caption');
  const view=readingView(result);
  renderReading(view,{list,legend});
  let shown=null;
  if(photo&&view.located){
    // The photograph at twice the size of the image the worker read.
    const img=document.createElement('img');
    Object.defineProperty(img,'naturalWidth',{value:800});
    Object.defineProperty(img,'naturalHeight',{value:600});
    shown=mountPhoto(view,{fig,photo:img});
  }
  const svg=shown?.svg??null;
  const link=linkReading(view,{list,photo:shown,caption});
  return {document,win,fig,list,legend,caption,svg,view,link,shown};
}
const lit=root=>[...root.querySelectorAll('.lit')].map(e=>e.tagName.toLowerCase()+':'+(e.dataset.line??'')+':'+(e.dataset.i??''));

test('confidence classes are the viewer legend thresholds',()=>{
  assert.deepEqual([.95,.949,.9,.8,.79,0].map(p=>confidenceClass(p).key),['c4','c3','c3','c2','c1','c1']);
});

test('the view keeps line text and order and drops geometry it cannot place',()=>{
  const r=face();
  r.points[2]=[[60,200],[1,1]];      // wrong length: no location for this line's signs
  r.signP[0]=[.97,2,.85];       // out of range: confidence unavailable for that sign
  r.bounds[0]=[30,20,900,60];        // clipped to the photograph
  const v=readingView(r);
  // The copied text: one line each, unidentified signs as x, an empty line as a dash.
  assert.equal(v.lines.map(l=>l.text).join('\n'),'A x DU\n—\nKA');
  assert.deepEqual(v.lines[0].signs.map(s=>s.p),[.97,null,.85]);
  assert.deepEqual(v.lines[0].signs.map(s=>s.point),[[50,40],[100,42],null]);
  assert.equal(v.lines[2].signs[0].point,null);
  assert.deepEqual(v.lines[0].band,[30,20,400,60]);
  assert.equal(v.located,true);
});

test('lines, signs and legend counts are rendered with screen-reader labels',()=>{
  const {list,legend}=page(face(),{photo:false});
  assert.deepEqual([...list.children].map(li=>li.textContent),['A x DU','—','KA']);
  const chips=list.querySelectorAll('.sign');
  assert.equal(chips.length,4);
  assert.equal(chips[1].getAttribute('aria-label'),'x, unidentified sign, line 1 sign 2 of 3, reading confidence under 80%');
  assert.match(chips[2].getAttribute('aria-label'),/80–90%, no location$/);
  assert.deepEqual([...chips].map(c=>c.tabIndex),[0,-1,-1,-1]);
  assert.equal(legend.querySelector('.legend-title').textContent,'Sign confidence');
  assert.doesNotMatch(legend.textContent,/accura|calibrat/i);
  assert.deepEqual([...legend.querySelectorAll('li')].map(li=>li.getAttribute('aria-label')),
    ['95% or more: 1 sign','90–95%: 1 sign','80–90%: 1 sign','under 80%: 1 sign']);
});

test('the adapter gives the shared panel located signs with their text indices and a region per located line',()=>{
  const v=readingView(face());
  assert.deepEqual(overlayLines(v),[
    {line:1,xs:[50,100],ys:[40,42],ps:[.97,.5],signs:[0,1]},
    {line:3,xs:[60],ys:[200],ps:[.92],signs:[0]}
  ]);
  const regions=lineRegions(v,[800,600],[2,2]);
  assert.deepEqual([...regions.keys()],[1,3]);
  // Around the line's signs, in photo pixels, with padding.
  assert.equal(regions.get(1).x,150);
  assert.ok(regions.get(1).width>100);
  // A line whose signs have no location falls back to its region.
  const r=face();
  r.points[0]=[null,null,null];
  assert.deepEqual(lineRegions(readingView(r),[800,600],[2,2]).get(1),{x:230,y:80,width:340,height:80});
});

test('the photo is the shared panel: controls, marks in photo pixels, confidence fills and traces',()=>{
  const {fig,svg,shown}=page(face());
  assert.equal(svg.getAttribute('viewBox'),'0 0 800 600');
  assert.equal(svg.getAttribute('aria-hidden'),'true');
  const dots=[...svg.querySelectorAll('.dot')];
  assert.deepEqual(dots.map(d=>[d.dataset.line,d.dataset.i,d.getAttribute('cx'),d.getAttribute('fill')]),
    [['1','0','100','var(--conf-c4)'],['1','1','200','var(--conf-c1)'],['3','0','120','var(--conf-c3)']]);
  assert.equal(dots[1].querySelector('title').textContent,'x · 50%');
  assert.equal(svg.querySelectorAll('.path').length,2);
  assert.equal(fig.querySelector('[data-tools]').hidden,false);
  assert.equal(fig.querySelector('[data-layers]').disabled,false);
  assert.equal(fig.querySelector('[data-lines]').hidden,false);
  assert.equal(fig.querySelector('[data-strip]').textContent,'Zoom to line');
  assert.equal(shown.stage.ariaLabel,'Tablet photo. Use arrow keys to pan when zoomed.');
});

test('focusing or choosing a sign lights its mark and line trace, and the reverse',()=>{
  const {win,fig,list,svg,caption,link}=page(face());
  const chip=list.querySelector('.sign[data-line="1"][data-i="1"]');
  chip.focus();
  assert.deepEqual(lit(svg).sort(),['circle:1:1','polyline:1:']);
  assert.ok(svg.classList.contains('focused'));
  assert.equal(caption.textContent,'Line 1 · sign 2 of 3 · x · reading confidence under 80%');
  // The line toolbar follows the selection.
  assert.equal(fig.querySelector('[data-prev]').disabled,true);
  assert.equal(fig.querySelector('[data-next]').disabled,false);
  chip.click();
  assert.equal(chip.getAttribute('aria-pressed'),'true');
  assert.equal(chip.tabIndex,0);
  assert.deepEqual(link.selected(),{line:1,sign:1});
  // A tap on a mark selects that sign in the list.
  svg.querySelector('.dot[data-line="3"]').dispatchEvent(new win.MouseEvent('click',{bubbles:true}));
  assert.deepEqual(link.selected(),{line:3,sign:0});
  assert.deepEqual(lit(list),['button:3:0']);
  assert.equal(list.querySelector('.sign[data-line="3"]').tabIndex,0);
  assert.equal(fig.querySelector('[data-next]').disabled,true);
  // A tap on a line trace: the whole line.
  svg.querySelector('.path[data-line="1"]').dispatchEvent(new win.MouseEvent('click',{bubbles:true}));
  assert.deepEqual(link.selected(),{line:1,sign:null});
  assert.ok(list.querySelector('li[data-line="1"]').classList.contains('lit'));
  assert.equal(list.querySelector('li[data-line="1"]').getAttribute('aria-current'),'true');
  assert.equal(list.querySelectorAll('[aria-pressed="true"]').length,0);
  assert.equal(svg.querySelectorAll('.dot.lit').length,2);
  // The toolbar's next line selects it.
  fig.querySelector('[data-next]').click();
  assert.deepEqual(link.selected(),{line:3,sign:null});
  // Zooming to a line keeps a sign chosen on it.
  list.querySelector('.sign[data-line="1"][data-i="2"]').click();
  fig.querySelector('[data-strip]').click();
  assert.deepEqual(link.selected(),{line:1,sign:2});
  fig.querySelector('[data-next]').click();
  assert.equal(caption.textContent,'Line 3 · 1 sign');
  assert.deepEqual(lit(svg).sort(),['circle:3:0','polyline:3:']);
});

test('a sign chosen before the photo is ready stays chosen and lit once the panel mounts',()=>{
  const {win,fig,list,view,caption}=page(face(),{photo:false});
  const early=linkReading(view,{list,photo:null,caption});
  list.querySelector('.sign[data-line="3"]').click();
  const img=win.document.createElement('img');
  Object.defineProperty(img,'naturalWidth',{value:800});
  Object.defineProperty(img,'naturalHeight',{value:600});
  const shown=mountPhoto(view,{fig,photo:img});
  const link=linkReading(view,{list,photo:shown,caption,selected:early.selected()});
  assert.deepEqual(link.selected(),{line:3,sign:0});
  assert.equal(list.querySelector('.sign[data-line="3"]').getAttribute('aria-pressed'),'true');
  assert.deepEqual(lit(shown.svg).sort(),['circle:3:0','polyline:3:']);
  assert.equal(fig.querySelector('[data-next]').disabled,true);
  assert.equal(caption.textContent,'Line 3 · sign 1 of 1 · KA · reading confidence 90–95%');
});

test('arrow keys move between signs and lines, skipping empty lines',()=>{
  const {document,list}=page(face());
  const key=k=>document.activeElement.dispatchEvent(new document.defaultView.KeyboardEvent('keydown',{key:k,bubbles:true}));
  list.querySelector('.sign').focus();
  key('End');
  assert.equal(document.activeElement.dataset.i,'2');
  key('ArrowDown');
  assert.equal(document.activeElement.dataset.line,'3');
  assert.deepEqual([...list.querySelectorAll('.sign[tabindex="0"]')].map(b=>b.dataset.line),['3']);
  key('ArrowUp');key('ArrowLeft');
  assert.deepEqual([document.activeElement.dataset.line,document.activeElement.dataset.i],['1','0']);
});

test('photo taps and keyboard focus reveal the chosen sign below a wrapping caption',()=>{
  const {win,fig,list,svg,caption}=page(face());
  fig.style.position='sticky';
  fig.getBoundingClientRect=()=>({bottom:caption.textContent.startsWith('Line 3')?310:285});
  const moves=[];
  win.scrollBy=({top})=>moves.push(top);
  for(const b of list.querySelectorAll('.sign'))b.getBoundingClientRect=()=>({top:280,bottom:310});
  svg.querySelector('.dot[data-line="3"]').dispatchEvent(new win.MouseEvent('click',{bubbles:true}));
  list.querySelector('.sign').focus();
  assert.deepEqual(moves,[-38,-13]);
});

test('a tapped sign is revealed within the pinch-zoomed visual viewport, not the layout viewport',()=>{
  const {win,fig,list,caption}=page(face());
  fig.style.position='sticky';
  fig.getBoundingClientRect=()=>({bottom:250});
  const moves=[];
  win.scrollBy=({top})=>moves.push(top);
  // Zoomed in: 400 px of the 844 px layout viewport are visible, starting 300 px down.
  Object.defineProperty(win,'visualViewport',{configurable:true,value:{offsetTop:300,height:400}});
  Object.defineProperty(win,'innerHeight',{configurable:true,value:844});
  const chip=list.querySelector('.sign[data-line="3"]');
  // Inside the layout viewport but below the visible part: a tap (no focus, as on iOS Safari) scrolls it into view.
  chip.getBoundingClientRect=()=>({top:760,bottom:790});
  chip.click();
  assert.deepEqual(moves,[98]);
  // Behind the photo's top edge when the visual viewport starts below the pinned panel.
  chip.getBoundingClientRect=()=>({top:280,bottom:310});
  chip.click();
  assert.deepEqual(moves,[98,-28]);
});

test('the sticky photo leaves room for focused controls and the word above a sign',()=>{
  const {document,list,caption}=page(face()),win=document.defaultView;
  const panel=document.createElement('section'),copy=document.createElement('button');
  panel.className='input';
  panel.style.position='sticky';
  document.body.append(panel,copy);
  panel.append(caption);
  panel.getBoundingClientRect=()=>({bottom:320});
  const moves=[];
  win.scrollBy=({top})=>moves.push(top);
  copy.getBoundingClientRect=()=>({top:200,bottom:244});
  revealBelowPhoto(copy,caption);
  const sign=list.querySelector('.sign'),words=document.createElement('div');
  words.className='words';
  sign.closest('li').prepend(words);
  words.getBoundingClientRect=()=>({top:300,bottom:326});
  sign.getBoundingClientRect=()=>({top:330,bottom:360});
  sign.focus();
  words.hidden=true;
  revealBelowPhoto(sign,caption);
  assert.deepEqual(moves,[-128,-28]);
});

test('scrolling beneath a stationary pointer keeps keyboard focus highlighted',()=>{
  const {document,list}=page(face()),win=document.defaultView;
  const [first,second]=list.querySelectorAll('.sign');
  first.focus();
  const mouse=type=>new win.PointerEvent(type,{bubbles:true,pointerType:'mouse'});
  second.dispatchEvent(mouse('pointerover'));
  assert.deepEqual(lit(list),['button:1:0']);
  second.dispatchEvent(mouse('pointermove'));
  assert.deepEqual(lit(list),['button:1:1']);
  list.dispatchEvent(mouse('pointerleave'));
  assert.deepEqual(lit(list),['button:1:0']);
});

test('without locations the reading is a linked list with no photo marks',()=>{
  for(const strip of [r=>{delete r.width;delete r.height;delete r.points;delete r.bounds},
    r=>{r.points=r.points.map(l=>l.map(()=>null));r.bounds=r.bounds.map(()=>null)}]){
    const r=face();
    strip(r);
    const {fig,list,svg,caption,view}=page(r);
    assert.equal(view.located,false);
    assert.equal(svg,null);
    assert.equal(fig.querySelector('[data-tools]').hidden,true);
    assert.equal(caption.textContent,'');
    assert.deepEqual([...list.children].map(li=>li.textContent),['A x DU','—','KA']);
    list.querySelector('.sign').focus();
    assert.equal(caption.textContent,'Line 1 · sign 1 of 3 · A · reading confidence 95% or more · no location');
  }
});

test('without confidence there are no colours and no legend',()=>{
  const r=face();
  r.confidence=r.signP; // Raw posteriors alone must never colour a sign.
  delete r.signP;
  const {list,legend}=page(r);
  assert.equal(legend.hidden,true);
  assert.equal(list.querySelectorAll('.unscored').length,4);
  assert.match(list.querySelector('.sign').getAttribute('aria-label'),/confidence unavailable/);
});

test('a pinned photo beside the reading leaves the entire column available',()=>{
  const {win,fig,list,caption}=page(face());
  fig.style.position='sticky';
  fig.getBoundingClientRect=()=>({right:500,bottom:600});
  const moves=[];
  win.scrollBy=({top})=>moves.push(top);
  Object.defineProperty(win,'visualViewport',{configurable:true,value:{offsetTop:0,height:720}});
  const chip=list.querySelector('.sign[data-line="3"]');
  chip.getBoundingClientRect=()=>({left:530,top:90,bottom:120});
  revealBelowPhoto(chip,caption);
  assert.deepEqual(moves,[]);
  chip.getBoundingClientRect=()=>({left:530,top:730,bottom:760});
  revealBelowPhoto(chip,caption);
  assert.deepEqual(moves,[48]);
});

test('word labels report the weakest supporting sign without changing copied text', () => {
  const token = new Window().document.createElement('span');
  token.textContent = 'gin2';
  const signs = readingView({lines:[['5(DISZ)','DUN3@G']], signP:[[.5039,.4672]]}).lines[0].signs;
  labelWord(token, signs, [0,1]);
  assert.equal(token.getAttribute('aria-label'), 'gin2, Lowest sign confidence 47%');
  assert.equal(token.textContent, 'gin2');
  labelWord(token, signs, [0,2]);
  assert.equal(token.title, 'Sign confidence unavailable');
});
