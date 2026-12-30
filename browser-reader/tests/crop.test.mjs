import {test} from 'node:test';
import assert from 'node:assert/strict';
import {moveBox} from '../crop.js';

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
