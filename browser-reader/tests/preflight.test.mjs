import assert from 'node:assert/strict';
import test from 'node:test';
import {checkImage} from '../image-check.js';

function file(hex,type){
  return new File([Buffer.from(hex.replaceAll(' ',''),'hex')],'input',{type});
}
const jpeg='ffd8 ffc0 000b08 0100 0200 01011100 ffd9';
const png='89504e470d0a1a0a 0000000d 49484452 00000200 00000100 0802000000 00000000 ';
const webp='52494646 16000000 57454250 56503858 0a000000 ';
test('JPEG, PNG and WebP dimensions are checked before decoding',async()=>{
  for(const f of [
    file(jpeg,'image/jpeg'),
    file(png+'00000000 49444154','image/png'),
    file(webp+'00000000 ff0100 ff0000','image/webp')
  ]) assert.deepEqual(await checkImage(f),{w:512,h:256});
});
test('rejects APNG and animated WebP',async()=>{
  await assert.rejects(checkImage(file(png+'00000008 6163544c','image/png')),/still photograph/);
  await assert.rejects(checkImage(file(webp+'02000000 ff0100 ff0000','image/webp')),/still photograph/);
});
test('rejects incomplete, mismatched and oversized files',async()=>{
  await assert.rejects(checkImage(file(jpeg,'image/png')),/JPEG/);
  await assert.rejects(checkImage(file('ffd8ff','image/jpeg')),/JPEG/);
  await assert.rejects(checkImage(file(jpeg.replace('0100 0200','ffff ffff'),'image/jpeg')),/16 megapixels/);
  await assert.rejects(checkImage({size:33*1024**2}),/32 MB/);
});
