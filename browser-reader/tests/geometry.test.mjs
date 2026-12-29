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
  assert.deepEqual(structuredClone(worker.linesOfSigns(input, 400)), {n: 3, pitch: 150, count: 3});
  input.scores.data[0] = .1;
  assert.throws(() => worker.linesOfSigns(input, 400), /Too few signs/);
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
