/** Optional local word suggestions. A dedicated worker starts only after the face worker exits.
 * The build prefixes this file with a verified wordRelease manifest. No photograph is passed in.
 */
async function asset(ref) {
  const response = await fetch(ref.file, {cache:'force-cache', credentials:'omit', mode:'same-origin', redirect:'error'});
  if (!response.ok) throw Error('Word model unavailable.');
  const body = await response.arrayBuffer();
  if (body.byteLength !== ref.bytes) throw Error('Incomplete word model.');
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', body));
  if (Array.from(hash, b => b.toString(16).padStart(2, '0')).join('') !== ref.sha256) {
    throw Error('Word model checksum failed.');
  }
  return body;
}

async function jsonAsset(ref) {
  return JSON.parse(new TextDecoder('utf-8', {fatal:true}).decode(await asset(ref)));
}

// Sorted pairs of (base-N context, label and end codes). Each key fits exactly in a JS integer.
function lookup(table, key) {
  let lo = 0, hi = table.length / 2;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    const n = table[2*mid];
    if (n === key) return table[2*mid + 1];
    if (n < key) lo = mid + 1;
    else hi = mid;
  }
  return 0;
}

function backoff(model, ids, k) {
  const base = model.defaults.length;
  const a = ids[k-2] ?? 0, b = ids[k-1] ?? 0, s = ids[k], d = ids[k+1] ?? 0, e = ids[k+2] ?? 0;
  const keys = [(((a*base+b)*base+s)*base+d)*base+e, (b*base+s)*base+d, s*base+d, b*base+s, s];
  let label = 0, end = 0;
  for (let i = 0; i < keys.length && !(label && end); i++) {
    const code = lookup(model.tables[i], keys[i]);
    label ||= Math.floor(code / 3);
    end ||= code % 3;
  }
  const form = model.forms[label ? label - 1 : model.defaults[s]];
  return {form, end:end !== 1};
}

function argmax(tensor, k) {
  const size = tensor.dims[2], start = k * size;
  let best = 0;
  for (let j = 0; j < size; j++) {
    if (!Number.isFinite(tensor.data[start+j])) throw Error('Invalid word score.');
    if (tensor.data[start+j] > tensor.data[start+best]) best = j;
  }
  return best;
}

function neuralForm(neural, id, label) {
  const [, sign, literal, codes] = neural.rows[id];
  const [bare, det] = neural.labels[label];
  const code = codes.charCodeAt(label);
  if (!code) return null;
  const token = code === 3 ? literal : code === 2 ? bare+'('+sign+')' : bare;
  return [det ? '{'+token+'}' : token, det, code === 3];
}

async function tag(model, ids, session) {
  const neural = model.neural;
  if (!neural) return ids.map((_, k) => backoff(model, ids, k));
  const values = BigInt64Array.from(ids, id => BigInt(neural.rows[id]?.[0] ?? 1));
  const signs = new ort.Tensor('int64', values, [1,ids.length]);
  let out;
  try {
    out = await session.run({signs});
    for (const [key, count] of [['labels',neural.labels.length],['ends',2]]) {
      const dims = out[key].dims;
      if (dims.length !== 3 || dims[0] !== 1 || dims[1] !== ids.length || dims[2] !== count) {
        throw Error('Unexpected word model shape.');
      }
    }
    return ids.map((id,k) => ({
      form:neural.rows[id] ? neuralForm(neural,id,argmax(out.labels,k)) : backoff(model,ids,k).form,
      end:argmax(out.ends,k) === 1
    }));
  } finally {
    signs.dispose();
    if (out) for (const tensor of Object.values(out)) tensor.dispose();
  }
}

function groupWords(labels, slots) {
  const words = [];
  let word, prevDet = false;
  for (let k = 0; k < labels.length; k++) {
    const {form,end} = labels[k];
    if (!form) return null;
    const [text,det,withheld] = form;
    if (!word) {
      word = {text:'',indices:[],withheld:false};
      words.push(word);
    } else if (!prevDet && (!det || !end)) word.text += '-';
    word.text += text;
    if (word.indices.at(-1) !== slots[k]) word.indices.push(slots[k]);
    word.withheld ||= withheld;
    prevDet = det;
    if (end) word = undefined;
  }
  return words;
}

async function wordLine(tokens, model, line, session) {
  if (!line.length) return [];
  const ids = [], slots = [];
  for (let i = 0; i < line.length; i++) {
    const token = line[i];
    if (!Object.hasOwn(tokens, token) || !tokens[token].length) return null;
    for (const id of tokens[token]) {
      ids.push(id);
      slots.push(i);
    }
  }
  return groupWords(await tag(model, ids, session), slots);
}

async function suggest(period, lines) {
  if (!Object.hasOwn(wordRelease.periods,period)) throw Error('Unsupported word model.');
  const record = wordRelease.periods[period];
  postMessage({event:'loading'});
  const [{tokens},model] = await Promise.all([jsonAsset(wordRelease.vocab),jsonAsset(record.table)]);
  let session;
  if (record.network) {
    for (const row of Object.values(model.neural.rows)) row[3] = atob(row[3]);
    importScripts('ort.wasm.min.js');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    session = await ort.InferenceSession.create(await asset(record.network), {executionProviders:['wasm']});
  }
  try {
    postMessage({event:'running'});
    const words = [];
    for (const line of lines) words.push(await wordLine(tokens,model,line,session));
    return {words};
  } finally {
    if (session) await session.release();
  }
}

onmessage = async ({data:{period,lines}}) => {
  try {
    postMessage({event:'done',result:await suggest(period,lines)});
  } catch {
    postMessage({event:'error',message:'Word suggestions unavailable. The sign reading is unchanged.'});
  }
};
