import assert from 'node:assert/strict';
import {createHash,webcrypto} from 'node:crypto';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {runInNewContext} from 'node:vm';

const code=readFileSync(new URL('../model-files.js',import.meta.url),'utf8');
const file={file:'example',bytes:4,sha256:createHash('sha256').update('abcd').digest('hex')};

test('model progress counts decoded bytes across workers without relying on Content-Length',async()=>{
  const events=[];
  const ctx={
    crypto:webcrypto,performance,
    fetch:async()=>new Response(new ReadableStream({start(controller){
      controller.enqueue(Buffer.from('ab'));
      controller.enqueue(Buffer.from('cd'));
      controller.close();
    }})),
    postMessage:e=>events.push(structuredClone(e))
  };
  runInNewContext(code,ctx);
  const load=ctx.modelLoader([{bytes:5},file],5);
  assert.equal(Buffer.from(await load(file)).toString(),'abcd');
  assert.deepEqual(events,[{event:'bytes',loaded:7,total:9},{event:'checking'}]);
  for(const invalid of ['abc','abcde','abce']){
    ctx.fetch=async()=>new Response(invalid);
    await assert.rejects(ctx.modelLoader([file])(file),/does not match/);
  }
});

test('only verified networks survive a fresh loader, corrupt or outdated entries are replaced',async()=>{
  const ref={...file,file:'face.onnx'};
  const entries=new Map();
  let requests=0;
  const store={
    match:key=>entries.get(key)?.clone(),
    put:(key,response)=>entries.set(key,response)
  };
  const ctx={crypto:webcrypto,performance,Response,postMessage(){},caches:{open:async()=>store},
    fetch:async()=>{requests++;return new Response('abcd')}};
  runInNewContext(code,ctx);
  const read=async()=>assert.equal(Buffer.from(await ctx.modelLoader([ref])(ref)).toString(),'abcd');
  await read();
  await read();
  assert.equal(requests,1);
  assert.equal(entries.size,1);
  const [key]=entries.keys();
  for(const [body,digest] of [['oops',ref.sha256],['abc',ref.sha256],['abcde',ref.sha256],['abcd','stale']]){
    entries.set(key,new Response(body,{headers:{'X-Model-SHA256':digest}}));
    const before=requests;
    await read();
    await read();
    assert.equal(requests,before+1);
  }
  await ctx.modelLoader([file])(file);
  assert.equal(entries.size,1);
});

test('storage failures allow a verified download and never excuse a bad one',async()=>{
  const ref={...file,file:'det.onnx'};
  for(const open of [
    async()=>{throw Error('disabled')},
    async()=>({match:async()=>undefined,put:async()=>{throw Error('quota')}})
  ]){
    const ctx={crypto:webcrypto,performance,Response,postMessage(){},caches:{open},
      fetch:async()=>new Response('abcd')};
    runInNewContext(code,ctx);
    assert.equal(Buffer.from(await ctx.modelLoader([ref])(ref)).toString(),'abcd');
    ctx.fetch=async()=>new Response('oops');
    await assert.rejects(ctx.modelLoader([ref])(ref),/does not match/);
  }
});
