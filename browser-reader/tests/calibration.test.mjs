import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import tables from '../calibration.cjs';
import snapshot from '../calibration-1.0.json' with {type:'json'};

const codes=['ach','lb','mb','na','nb','oa','oakk','ob','ur3'];
const periods=tables(snapshot,codes);
const worker={importScripts(){},ort:{env:{wasm:{}}}};
runInNewContext(readFileSync(new URL('../reader.js',import.meta.url),'utf8'),worker);

test('the rounded posterior belongs to the first inclusive upper edge for each period',()=>{
  for(const code of codes){
    const model=periods[code].calibration;
    for(const [i,edge] of model.edges.entries()){
      const scores=[edge-.00049,edge,edge+.00049,edge+.00051].map(x=>Math.min(x,1));
      const expected=[i,i,i,Math.min(i+1,model.p.length-1)].map(j=>model.p[j]);
      assert.deepEqual([...worker.signProbabilities([scores],model)[0]],expected,code+' '+edge);
    }
  }
  assert.equal(worker.signProbabilities([[1]],{edges:[.5],p:[.6]})[0][0],.6);
  assert.deepEqual([.0625,.1875,.5625,.6875,.5005,.5015].map(worker.roundedScore),
    [.062,.188,.562,.688,.5,.501]);
  assert.throws(()=>tables(snapshot,['missing']),/Missing or invalid sign calibration/);
});

test('P224387 Neo-Assyrian first line uses sign probabilities without altering frame scores',()=>{
  const first=Object.freeze([.998812537522851,.9719541807855676,.989726024991812,.9283801383566207,
    .7803983439309613,.05552647379370078,.5847668152672605,.14788775101544363]);
  assert.deepEqual([...worker.signProbabilities([first],periods.na.calibration)[0]],
    [.9262,.8563,.8714,.7914,.595,.4023,.5615,.4023]);
});
