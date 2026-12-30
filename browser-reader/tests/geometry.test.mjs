import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {runInNewContext} from 'node:vm';

// Exercise the shipped classic worker without loading models or a browser.
const worker = {
  importScripts() {},
  ort: {env: {wasm: {}}},
  release: {shared: {}, periods: {}},
};
runInNewContext(readFileSync(new URL('../reader.js', import.meta.url), 'utf8'), worker);

test('the detector passes the median sign height, before rounding to a line count', () => {
  const input = {
    scores: {data: [.9, .8, .7, .2], dims: [1, 4, 1]},
    pred_boxes: {data: [.5,.5,.2,.25, .5,.5,.2,.375, .5,.5,.2,.5, .5,.5,.2,.1]},
  };
  assert.deepEqual(structuredClone(worker.linesOfSigns(input, 400, 300)), {
    n:3,pitch:150,count:3,detections:[[150,200,.9],[150,200,.8],[150,200,.7]]
  });
  input.scores.data[0] = .1;
  assert.throws(() => worker.linesOfSigns(input, 400), /Too few signs/);
});

test('nearby detections pull a row into place without moving signs horizontally or crossing rows',()=>{
  const rows=[[[15,12],[30,12]],[[18,32]],[],[null]];
  worker.alignRows(rows,[[15,7,1],[30,7,1],[18,27,1]],10,50);
  assert.deepEqual(rows,[[[15,7],[30,7]],[[18,27]],[],[null]]);
  const reversed=[[[10,20]],[[10,10]]];
  worker.alignRows(reversed,[[10,12,1],[8,19,1],[12,15,1]],10,50);
  assert.deepEqual(reversed,[[[10,20]],[[10,10]]]);
});

// Real obverse, rotated by -3 degrees. The 391px resize was truncated to 388px for inference.
// The expected coordinates follow the Reader's inverse transform and Ur III display offsets.
const pixels = {scaledWidth:391, scaledHeight:448, a:-3};
function locate(cell, pitch) {
  return structuredClone(worker.positions({gridWidth:97,cell}, pixels, 369, 422, 'ur3', pitch));
}
test('map frame centers to the selected photo, preserve gaps and clip context strips', () => {
  const pitch = 60.90888023376465;
  const result = locate([[1068, null, 1182], [], [2633,2654,2684], [43]], pitch);
  assert.deepEqual(result.points, [
    [[38.3,91.4],null,[103.2,98]], [], [[100,324.6],[179.1,320.4],[292.2,314.5]], [[188,4.5]],
  ]);
  assert.equal(result.bounds[1], null);
  assert.equal(result.bounds[3][1], 0);
  for (const [left,top,right,bottom] of result.bounds.filter(Boolean)) {
    assert.equal(left, 0);
    assert.equal(right, result.width);
    assert.ok(top >= 0 && bottom <= result.height);
    assert.ok(Math.abs(bottom-top-3*pitch) < 1e-8);
  }
});
test('missing scale or invalid frames cannot produce a location', () => {
  for (const result of [locate([[1068]]), locate([[null]],60), locate([[-1]],60), locate([[97*28]],60)]) {
    assert.deepEqual(result.points, [[null]]);
    assert.deepEqual(result.bounds, [null]);
  }
});

test('incomplete or nonfinite detections cannot move a marker',()=>{
  const detections=[[10,18,.8],[12,18,.9]];
  for(const boxes of [detections,[...detections,[NaN,18,1]],[...detections,[10,18,NaN]]]){
    const points=[[[10,13]]];
    worker.alignRows(points,boxes,10,40);
    assert.deepEqual(points,[[[10,13]]]);
  }
});

test('oversized regions suggest a tighter crop before allocating OpenCV buffers', () => {
  const scope = {};
  runInNewContext(readFileSync(new URL('../preprocess.js', import.meta.url), 'utf8'), scope);
  assert.throws(() => scope.facePixels({cols:700, rows:1933}, 27), /Adjust crop/);
  assert.throws(() => scope.facePixels({cols:100, rows:1933}, 36), /Adjust crop/);
});

test('only complete automatic surfaces with matching dimensions use the bottom correction',()=>{
  const inputs={gridWidth:40,cell:[[4*40+32],[],[9*40+32]],lines:[['A'],[],['B']],score:-12};
  const original=structuredClone(inputs);
  const pixels={scaledWidth:160,scaledHeight:160,a:0};
  const boxes=[[4,88,.7],[4,108,.8],[4,148,.9]];
  const view=(period,size,dets=boxes,reading=inputs)=>
    structuredClone(worker.positions(reading,pixels,160,160,period,20,dets,size));
  for(const period of ['ur3','na']){
    const full=[160,160],now=view(period),next=view(period,full);
    // Cell centers y=72 and 152. The first hits the edge limiter and the
    // last lies 0.4 heights from the bottom, between the first two knots.
    assert.equal(next.points[0][0][1],36);
    assert.equal(next.points[2][0][1],130.5);
    assert.notEqual(next.points[2][0][1],now.points[2][0][1]);
    assert.deepEqual(next.points.flat().map(p=>p[0]),now.points.flat().map(p=>p[0]));
    assert.equal(next.bounds[1],null);
    assert.deepEqual(next.bounds[2],[0,100,160,160]);
    assert.deepEqual(view(period,[160,159]),now);
    for(const bad of [[],boxes.slice(0,2),[...boxes,[8,NaN,.8]]])
      assert.deepEqual(view(period,full,bad),view(period,undefined,bad));
    const gap={...inputs,cell:[[null],...inputs.cell]};
    assert.deepEqual(view(period,full,boxes,gap),view(period,undefined,boxes,gap));
  }
  for(const period of ['oa','ob','oakk','nb','mb','ach','lb'])
    assert.deepEqual(view(period,[160,160]),view(period));
  assert.deepEqual(inputs,original);
});

test('the vertical correction interpolates continuously and clamps beyond its anchors',()=>{
  const expected=[.9085,1.4615,1.8265,2.0735,2.2415,2.2915];
  for(const [i,value]of expected.entries()){
    assert.ok(Math.abs(worker.verticalOffset(.25+i/2)+value)<1e-10);
    if(i)assert.ok(Math.abs(worker.verticalOffset(i/2)+(expected[i-1]+value)/2)<1e-10);
  }
  assert.equal(worker.verticalOffset(0),-.9085);
  assert.equal(worker.verticalOffset(7),-2.2915);
});
