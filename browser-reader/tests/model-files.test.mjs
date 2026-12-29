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
