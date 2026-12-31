import {test} from 'node:test';
import assert from 'node:assert/strict';
import {Window} from 'happy-dom';
import {editCrop,moveBox} from '../crop.js';

test('moving a crop preserves its dimensions at every photo edge', () => {
  const box = [10,20,80,90];
  assert.deepEqual(moveBox(box,'move',-21,-31,100,110), [0,0,70,70]);
  assert.deepEqual(moveBox(box,'move',41,47,100,110), [30,40,100,110]);
  assert.deepEqual(box,[10,20,80,90]);
});

test('crop handles use original pixels and never invert or exceed the image', () => {
  const box = [10,20,80,90];
  assert.deepEqual(moveBox(box,'nw',99,99,100,110), [48,58,80,90]);
  assert.deepEqual(moveBox(box,'ne',25,-40,100,110), [10,0,100,90]);
  assert.deepEqual(moveBox(box,'sw',-20,15.7,100,110), [0,20,80,106]);
  assert.deepEqual(moveBox(box,'se',-99,-99,100,110), [10,20,42,52]);
});

test('crop editing waits for the image dimensions before accepting input', async t => {
  const win=new Window();
  globalThis.document=win.document;
  t.after(()=>{delete globalThis.document;win.close()});
  const result=editCrop(document.body,{url:'about:blank'},[0,0,100,80]);
  const frame=document.querySelector('.crop-frame');
  const arrow=()=>frame.onkeydown(new win.KeyboardEvent('keydown',{key:'ArrowRight'}));
  assert.doesNotThrow(arrow);
  assert.doesNotThrow(()=>frame.onpointerdown({isPrimary:true,button:0}));
  const apply=document.querySelector('[data-apply]');
  assert.equal(apply.disabled,true);
  const image=document.querySelector('img');
  Object.defineProperties(image,{naturalWidth:{value:140},naturalHeight:{value:100}});
  image.onload();
  frame.dispatchEvent(new win.KeyboardEvent('keydown',{key:'ArrowRight'}));
  assert.equal(document.querySelector('input').value,'1');
  assert.equal(apply.disabled,false);
  document.querySelector('[data-cancel]').click();
  assert.equal(await result,undefined);
});
