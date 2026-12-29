import assert from 'node:assert/strict';
import test from 'node:test';
import {readPickle} from '../decoder/pickle.ts';
import {buildItos,decodeFace} from '../decoder/index.ts';
test('rejects global references, constructors, calls and persistent references',()=>{
  for(const code of [0x63,0x93,0x52,0x62,0x69,0x6f,0x81,0x92,0x50,0x51]){
    assert.throws(()=>readPickle(Uint8Array.of(0x80,4,code,0x2e)),/not plain data/);
  }
});
test('a repeated sign across a blank is retained',()=>{
  const itos=buildItos(['A','<nl>']);
  const x=Float32Array.from([0,0,30,0,30,0,0,0,0,0,30,0]);
  const got=decodeFace(x,[1,1,3,4],itos,null,{alpha:0,beta:0,blankPenalty:0});
  assert.deepEqual(got.lines,[['A','A']]);
});
