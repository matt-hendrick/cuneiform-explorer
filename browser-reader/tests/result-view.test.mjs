import assert from 'node:assert/strict';
import test from 'node:test';
import {Window} from 'happy-dom';
import {confidenceClass,linkReading,markAt,readingView,renderReading,revealBelowPhoto} from '../result-view.js';

// The face result as the worker returns it, with geometry in the pixels of the displayed photo.
const face=()=>({
  lines:[['A','<unk>','DU'],[],['KA']],
  confidence:[[.97,.5,.85],[],[.92]],
  cell:1,gridWidth:4,score:-1,
  width:400,height:300,
  points:[[[50,40],[100,42],null],[],[[60,200]]],
  bounds:[[30,20,200,60],null,[40,180,120,220]]
});

function page(result){
  const {document}=new Window();
  document.body.innerHTML='<ol id="result"></ol><div id="legend"></div><p id="caption"></p>';
  const list=document.getElementById('result'),legend=document.getElementById('legend'),caption=document.getElementById('caption');
  const view=readingView(result);
  const svg=renderReading(view,{list,legend});
  if(svg)document.body.append(svg);
  const link=linkReading(view,{list,svg,caption});
  return {document,list,legend,caption,svg,view,link};
}
const lit=root=>[...root.querySelectorAll('.lit')].map(e=>e.tagName.toLowerCase()+':'+(e.dataset.line??'')+':'+(e.dataset.i??''));

test('confidence classes are the viewer legend thresholds',()=>{
  assert.deepEqual([.95,.949,.9,.8,.79,0].map(p=>confidenceClass(p).key),['c4','c3','c3','c2','c1','c1']);
});

test('the view keeps line text and order and drops geometry it cannot place',()=>{
  const r=face();
  r.points[2]=[[60,200],[1,1]];      // wrong length: no location for this line's signs
  r.confidence[0]=[.97,2,.85];       // out of range: confidence unavailable for that sign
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
  const {list,legend,svg}=page(face());
  assert.deepEqual([...list.children].map(li=>li.textContent),['A x DU','—','KA']);
  const chips=list.querySelectorAll('.sign');
  assert.equal(chips.length,4);
  assert.equal(chips[1].getAttribute('aria-label'),'x, unidentified sign, line 1 sign 2 of 3, confidence under 80%');
  assert.match(chips[2].getAttribute('aria-label'),/80–90%, no location$/);
  assert.deepEqual([...chips].map(c=>c.tabIndex),[0,-1,-1,-1]);
  assert.equal(legend.querySelector('.legend-title').textContent,'Sign confidence');
  assert.doesNotMatch(legend.textContent,/accura|calibrat/i);
  assert.deepEqual([...legend.querySelectorAll('li')].map(li=>li.getAttribute('aria-label')),
    ['95% or more: 1 sign','90–95%: 1 sign','80–90%: 1 sign','under 80%: 1 sign']);
  assert.equal(svg.getAttribute('viewBox'),'0 0 400 300');
  assert.equal(svg.getAttribute('aria-hidden'),'true');
  assert.equal(svg.querySelectorAll('.mark').length,3);
  assert.equal(svg.querySelectorAll('.band').length,2);
});

test('focusing or choosing a sign lights its mark and line region, and the reverse',()=>{
  const {document,list,svg,caption,link}=page(face());
  const chip=list.querySelector('.sign[data-line="1"][data-i="1"]');
  chip.focus();
  assert.deepEqual(lit(svg).sort(),['g:1:1','rect:1:']);
  assert.ok(svg.classList.contains('focused'));
  assert.equal(caption.textContent,'Line 1 · sign 2 of 3 · x · confidence under 80%');
  chip.click();
  assert.equal(chip.getAttribute('aria-pressed'),'true');
  assert.equal(chip.tabIndex,0);
  assert.deepEqual(link.selected(),{line:1,sign:1});
  // A tap on the photograph near a mark selects that sign in the list.
  svg.getBoundingClientRect=()=>({left:0,top:0,width:200,height:150});
  svg.dispatchEvent(new document.defaultView.MouseEvent('click',{clientX:30,clientY:100,bubbles:true}));
  assert.deepEqual(link.selected(),{line:3,sign:0});
  assert.deepEqual(lit(list),['button:3:0']);
  assert.equal(list.querySelector('.sign[data-line="3"]').tabIndex,0);
  // Inside a line region but away from marks: the whole line.
  svg.dispatchEvent(new document.defaultView.MouseEvent('click',{clientX:90,clientY:15,bubbles:true}));
  assert.deepEqual(link.selected(),{line:1,sign:null});
  assert.ok(list.querySelector('li[data-line="1"]').classList.contains('lit'));
  assert.equal(list.querySelector('li[data-line="1"]').getAttribute('aria-current'),'true');
  assert.equal(list.querySelectorAll('[aria-pressed="true"]').length,0);
  assert.equal(svg.querySelectorAll('.mark.lit').length,2);
  // Away from every mark and region: nothing.
  svg.dispatchEvent(new document.defaultView.MouseEvent('click',{clientX:190,clientY:140,bubbles:true}));
  assert.equal(link.selected(),null);
  assert.deepEqual(lit(svg),[]);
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
  const {document,list,svg,caption}=page(face()),win=document.defaultView;
  const panel=document.createElement('section');
  panel.className='input';
  panel.style.position='sticky';
  document.body.append(panel);
  panel.append(caption);
  panel.getBoundingClientRect=()=>({bottom:caption.textContent.startsWith('Line 3')?310:285});
  svg.getBoundingClientRect=()=>({left:0,top:0,width:200,height:150});
  const moves=[];
  win.scrollBy=({top})=>moves.push(top);
  for(const b of list.querySelectorAll('.sign'))b.getBoundingClientRect=()=>({top:280,bottom:310});
  svg.dispatchEvent(new win.MouseEvent('click',{clientX:30,clientY:100,bubbles:true}));
  list.querySelector('.sign').focus();
  assert.deepEqual(moves,[-38,-13]);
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

test('overlapping context strips track the nearest reading, including clipped first rows',()=>{
  const photo=face();
  photo.bounds=[[0,0,400,240],null,[0,60,400,300]];
  const v=readingView(photo);
  assert.deepEqual(markAt(v,220,70,10),{line:1,sign:null});
  assert.deepEqual(markAt(v,220,148,10),{line:3,sign:null});
  assert.deepEqual(markAt(v,220,205,10),{line:3,sign:null});
});

test('markAt prefers the nearest sign within reach over a line region',()=>{
  const v=readingView(face());
  assert.deepEqual(markAt(v,52,41,10),{line:1,sign:0});
  assert.deepEqual(markAt(v,150,30,10),{line:1,sign:null});
  assert.equal(markAt(v,390,290,10),null);
});

test('without locations the reading is a linked list with no photo marks',()=>{
  for(const strip of [r=>{delete r.width;delete r.height;delete r.points;delete r.bounds},
    r=>{r.points=r.points.map(l=>l.map(()=>null));r.bounds=r.bounds.map(()=>null)}]){
    const r=face();
    strip(r);
    const {list,svg,caption,view}=page(r);
    assert.equal(view.located,false);
    assert.equal(svg,null);
    assert.equal(caption.textContent,'');
    assert.deepEqual([...list.children].map(li=>li.textContent),['A x DU','—','KA']);
    list.querySelector('.sign').focus();
    assert.equal(caption.textContent,'Line 1 · sign 1 of 3 · A · confidence 95% or more · no location');
  }
});

test('without confidence there are no colours and no legend',()=>{
  const r=face();
  delete r.confidence;
  const {list,legend}=page(r);
  assert.equal(legend.hidden,true);
  assert.equal(list.querySelectorAll('.unscored').length,4);
  assert.match(list.querySelector('.sign').getAttribute('aria-label'),/confidence unavailable/);
});
