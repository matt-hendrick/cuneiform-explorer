import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {webcrypto} from 'node:crypto';
import test from 'node:test';
import {runInNewContext} from 'node:vm';

function worker(overrides = {}) {
  const ctx = {performance,...overrides};
  runInNewContext(readFileSync(new URL('../model-files.js', import.meta.url), 'utf8'), ctx);
  runInNewContext(readFileSync(new URL('../words.js', import.meta.url), 'utf8'), ctx);
  return ctx;
}

test('lookup chooses label and word end independently, most specific first', () => {
  const {backoff} = worker();
  const ids = [1,2,1]; // in base 3: # 1 2 1 # = 48, 1 2 1 = 16
  const model = {defaults:[-1,0,0], forms:[['a',false,false],['b',false,false]],
    tables:[[48,6], [16,4],[],[],[2,5]]};
  assert.deepEqual(structuredClone(backoff(model,ids,1)),{form:model.forms[1],end:false});
  assert.deepEqual(structuredClone(backoff(model,ids,2)),{form:model.forms[0],end:true});
});

test('each suggested word keeps its source indices, including repeated or split tokens', async () => {
  const {wordLine} = worker();
  const model = {defaults:[-1,0,1],forms:[['pa',false,false],['du',false,false]],tables:[[],[],[],[],[]]};
  const tokens = {'PA-DU':[1,2],PA:[1]};
  const words = await wordLine(tokens,model,['PA-DU','PA']);
  assert.deepEqual(structuredClone(words),[
    {text:'pa',indices:[0],withheld:false},
    {text:'du',indices:[0],withheld:false},
    {text:'pa',indices:[1],withheld:false},
  ]);
  assert.equal(await wordLine(tokens,model,['<unk>']),null);
  assert.deepEqual(structuredClone(await wordLine(tokens,model,[])),[]);
});

test('determinatives, repeated signs, and abstentions keep their positions', () => {
  const {groupWords} = worker();
  const labels = [
    {form:['{d}',true,false],end:false},
    {form:['en',false,false],end:false},
    {form:['lil2',false,false],end:true},
    {form:['DISZ',false,true],end:true},
  ];
  assert.deepEqual(structuredClone(groupWords(labels,[0,1,2,3])),[
    {text:'{d}en-lil2',indices:[0,1,2],withheld:false},
    {text:'DISZ',indices:[3],withheld:true},
  ]);
  assert.equal(groupWords([{form:null,end:true}],[0]),null);
});

test('tagger uses the first maximum and the spelling verified for this sign', () => {
  const {argmax,neuralForm} = worker();
  assert.equal(argmax({data:[4,4,8,8],dims:[1,2,2]},1),0);
  const neural = {rows:{1:[2,'DU','DU','\x00\x01\x02\x03']},
    labels:[['x',false],['du',false],['kux',false],['2(disz)',false]]};
  assert.equal(neuralForm(neural,1,0),null);
  assert.deepEqual(structuredClone(neuralForm(neural,1,1)),['du',false,false]);
  assert.deepEqual(structuredClone(neuralForm(neural,1,2)),['kux(DU)',false,false]);
  assert.deepEqual(structuredClone(neuralForm(neural,1,3)),['DU',false,true]);
});

test('reject changed bytes and never include sign text in a request or an error', async () => {
  const calls=[], events=[];
  const vocab={file:'words-vocab.json',sha256:'0'.repeat(64),bytes:2};
  const ctx = worker({
    crypto:webcrypto, TextDecoder,
    fetch:async (url,opts)=>{calls.push([url,opts]);return new Response('{}')},
    wordRelease:{vocab,periods:{ur3:{table:{...vocab,file:'words-ur3.json'}}}},
    postMessage:message=>events.push(message),
  });
  assert.equal(calls.length,0);
  await ctx.onmessage({data:{period:'unknown',lines:[['PRIVATE']]}});
  assert.equal(calls.length,0);
  await ctx.onmessage({data:{period:'ur3',lines:[['PRIVATE']]}});
  assert.deepEqual(calls.map(([url])=>url),['words-vocab.json','words-ur3.json']);
  assert.ok(calls.every(([,opts])=>!opts.body && opts.credentials==='omit' && opts.mode==='same-origin'));
  assert.deepEqual(events.map(e=>e.event).filter(e=>e!=='bytes'&&e!=='checking'),['error','loading','error']);
  assert.ok(!JSON.stringify({calls,events}).includes('PRIVATE'));
});
