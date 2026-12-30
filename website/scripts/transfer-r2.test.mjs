import "./r2-progress.test.mjs";
import { test } from "node:test";
import { patchResearch } from "./patch-research.mjs";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { objectOf } from "./r2.mjs";
import { spawnSync } from "node:child_process";
import { plan, transfer, difference, applyDifference, checkDifference } from "./transfer-r2.mjs";

import { linkChecker } from "./check-links.mjs";
import { stageObjects } from "./stage-objects.mjs";

test("query links into the current tablet use its in-memory line IDs", () => {
  const root = join(tmpdir(), "memory-only");
  const links = linkChecker(root, undefined, new Set(["tablets/P1/index.html"]));
  links.check(join(root, "tablets/P1/index.html"), '<p id="line-3"></p><a href="/tablets/P1/?hit=x#line-3">line</a><a href="?hit=x#line-4">missing</a>');
  assert.deepEqual(links.broken, ["/tablets/P1/: ?hit=x#line-4"]);
});

test("one stage scan preserves the manifest and checks files and fragments", async t => {
  const root = await mkdtemp(join(tmpdir(), "stage-scan-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const files = {
    "guide/index.html": '<a href="/">Home</a><h2 id="read">Read</h2>',
    "index.html": '<a href="/guide/#read">Guide</a><a href="/downloads/1/model.zip">Model</a>',
    "downloads/1/model.zip": Buffer.alloc(300000, 123),
  };
  for (const [file, body] of Object.entries(files)) {
    await mkdir(join(root, file, ".."), { recursive: true });
    await writeFile(join(root, file), body);
  }
  const expected = Object.keys(files).sort().map(file => ({
    file, key: file, bytes: Buffer.byteLength(files[file]),
    sha256: createHash("sha256").update(files[file]).digest("hex"),
    ...objectOf("v1", file),
  }));
  assert.equal(JSON.stringify(await stageObjects(root, "v1", "v1")), JSON.stringify(expected));
  await writeFile(join(root, "index.html"), '<a href="/guide/#gone">Gone</a><img src="/missing.svg">');
  await assert.rejects(stageObjects(root, "v1", "v1"), /guide\/#gone[\s\S]*missing\.svg/);
});

test("resume without overwriting or serving gzipped indexes as decoded bytes", async t => {
  const root = await mkdtemp(join(tmpdir(), "stage-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  async function stage(id, text) {
    const dir = join(root, id);
    const objects = [];
    for (const [file, body] of [["index.html", id], ["downloads/v1/SHA256SUMS", text],
      ["assets/" + id + "/data/1.bin.gz", "index"]]) {
      const path = join(dir, "site", file);
      await mkdir(join(path, ".."), { recursive: true });
      await writeFile(path, body);
      objects.push({ file, ...objectOf(id, file), bytes: body.length,
        sha256: createHash("sha256").update(body).digest("hex") });
    }
    await writeFile(join(dir, "manifest.json"), JSON.stringify({ id, objects }));
    return dir;
  }
  const previous = await stage("a", "same");
  const dir = await stage("b", "same");
  const next = await plan(dir, [previous]);
  assert.equal(next.reused, 1);
  await assert.rejects(plan(await stage("c", "changed"), [dir]), /Immutable key conflict/);
  const data = new Map();
  let interrupt = true;
  const store = {
    get: key => data.get(key),
    put({ Key, IfNoneMatch, Body, ...headers }) {
      assert.equal(IfNoneMatch, "*");
      if (data.has(Key)) throw Object.assign(Error("Already present"), { $metadata: { httpStatusCode: 412 } });
      if (interrupt && Key.endsWith(".gz")) throw Error("offline");
      data.set(Key, { ...headers, Body: [Body] });
    },
  };
  await assert.rejects(transfer(dir, next, store, false), /Missing remote/);
  assert.equal(data.size, 0);
  await assert.rejects(transfer(dir, next, store, true), /offline/);
  assert(!data.has("index.html")); // No pages until all assets are ready.
  interrupt = false;
  assert.deepEqual(await transfer(dir, next, store, true), { processed: 3, written: 2 });
  assert.deepEqual(await transfer(dir, next, store, false), { verified: 3, written: 0 });
  const index = data.get("assets/b/data/1.bin.gz");
  assert.equal(index.ContentType, "application/gzip");
  index.ContentEncoding = "gzip";
  await assert.rejects(transfer(dir, next, store, true), /headers differ/);
  delete index.ContentEncoding;
  index.Body = [Buffer.from("stale")];
  await assert.rejects(transfer(dir, next, store, true), /bytes differ/);
});

const oldPage = "research/index.html";
const asset = "_astro/new.css";
const base = { "index.html": '<link rel="canonical" href="https://example.org/">',
  "research/index.html": "old", "_astro/old.css": "before", "downloads/v1/SHA256SUMS": "same" };
const updated = { ...base, "research/index.html": "new", [asset]: "after" };
delete updated["_astro/old.css"];

async function fixture(t, files = base) {
  const root = await mkdtemp(join(tmpdir(), "diff-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  async function stage(files, patch = false, id = "a", versions = {}) {
    const dir = await mkdtemp(join(root, "stage-"));
    const objects = [];
    for (const [file, body] of Object.entries(files)) {
      objects.push({ file, ...objectOf(id, file), bytes: body.length,
        sha256: createHash("sha256").update(body).digest("hex") });
      if (patch && file.startsWith("downloads/")) continue; // Sparse on disk, complete manifest.
      const path = join(dir, "site", file);
      await mkdir(join(path, ".."), { recursive: true });
      await writeFile(path, body);
    }
    await writeFile(join(dir, "manifest.json"), JSON.stringify({ id, objects, patch, ...versions }));
    return dir;
  }
  const previous = await stage(files);
  const next = await stage(updated, true);
  const data = new Map(), events = [];
  const store = {
    get(key) {
      events.push("get " + key);
      return data.get(key);
    },
    delete({ Key, IfMatch }) {
      assert.equal(IfMatch, data.get(Key).ETag, "concurrent delete");
      events.push("delete " + Key);
      data.delete(Key);
    },
    put({ Key, Body, IfNoneMatch, IfMatch, ...headers }) {
      events.push("put " + Key);
      const old = data.get(Key);
      if (old) {
        assert.equal(IfNoneMatch, undefined);
        assert.equal(IfMatch, old.ETag, "concurrent write");
      } else {
        assert.equal(IfNoneMatch, "*");
        assert.equal(IfMatch, undefined);
      }
      data.set(Key, { ...headers, Body: [Body], ETag: '"tag-' + events.length + '"' });
    },
  };
  await transfer(previous, await plan(previous), store, true);
  events.length = 0;
  return { previous, next, stage, store, data, events };
}

test("sparse update, check and rollback touch only the difference", async t => {
  const { previous, next, store, data, events } = await fixture(t);
  const delta = await difference(next, previous);
  const changed = { objects: delta.changes.map(c => c.row) };
  assert.equal(delta.retained, 1);
  assert.deepEqual(await applyDifference(delta, store), { verified: 2, written: 2, removed: 0 });
  assert.deepEqual(events.slice(0, 2).sort(), ["get " + asset, "get " + oldPage]);
  assert.deepEqual(events.slice(2), ["put " + asset, "get " + asset, "put " + oldPage, "get " + oldPage]);
  assert.deepEqual(await applyDifference(delta, store), { verified: 2, written: 0, removed: 0 });
  assert.deepEqual(await transfer(next, changed, store, false), { verified: 2, written: 0 });
  assert.deepEqual(await applyDifference(await difference(previous, next), store), { verified: 2, written: 1, removed: 0 });
  assert.equal(data.get(oldPage).Body[0].toString(), "old");
  assert(data.has(asset) && data.has("_astro/old.css"));
  await assert.rejects(transfer(next, changed, store, false), /Remote bytes differ/);
  const run = mode => spawnSync(process.execPath, [join(import.meta.dirname, "transfer-r2.mjs"), mode, next,
    ...(mode === "diff" ? [previous] : [])], { encoding: "utf8", env: {} });
  assert.equal(run("diff").status, 0);
  assert.match(run("upload").stderr, /Sparse stages require apply/);
});

test("invalid or irreversible deltas stop offline", async t => {
  const { previous, next, stage } = await fixture(t);
  await assert.rejects(difference(previous, previous), /different stage/);
  assert.equal((await difference(await stage(base, false, "b"), previous)).changes.length, 0);
  await assert.rejects(difference(await stage({ ...base, "index.html": "bad" }), previous), /origins/);
  await assert.rejects(difference(next, await stage({ ...base, "index.html": base["index.html"] + "!" })), /outside scoped/);
  await assert.rejects(difference(await stage({ ...base, "_astro/old.css": "oops" }), previous), /Immutable/);
  const extra = await stage({ ...base, "extra/index.html": "extra" });
  await assert.rejects(difference(next, extra), /changed release data/);
  await assert.rejects(difference(await stage({ ...base, "extra/index.html": "extra" }, true), previous), /changed release data/);
});

test("preflight rejects stale, missing or unguarded pages and conflicting assets before writing", async t => {
  const { previous, next, store, data, events } = await fixture(t);
  const delta = await difference(next, previous);
  const page = data.get(oldPage);
  for (const bad of [undefined, { ...page, Body: [Buffer.from("bad")] },
    { ...page, CacheControl: "public" }, { ...page, ETag: "*" }]) {
    data.set(oldPage, bad);
    await assert.rejects(applyDifference(delta, store), /previous page|headers differ|strong ETag/);
  }
  data.set(oldPage, page);
  data.set(asset, data.get("_astro/old.css"));
  await assert.rejects(applyDifference(delta, store), /Immutable/);
  data.delete(asset);
  await writeFile(join(next, "site/research/index.html"), "bad"); // Same length as the intended page.
  const diff = spawnSync(process.execPath, [join(import.meta.dirname, "transfer-r2.mjs"), "diff", next, previous],
    {encoding:"utf8", env:{}});
  assert.equal(diff.status, 0, diff.stderr); // Diff compares manifests. Apply checks files before writing.
  await assert.rejects(applyDifference(delta, store), /Changed file/);
  assert(!events.some(e => e.startsWith("put ")));

  await writeFile(join(next, "site", oldPage), updated[oldPage]);
  await writeFile(join(next, "site", asset), "stale");
  await assert.rejects(applyDifference(delta, store), /Changed file/);
  assert(!events.some(e => e.startsWith("put ")));
  await writeFile(join(next, "site", asset), updated[asset]);
  await rm(join(previous, "site", oldPage)); // Previous bytes come from the remote, not the local archive.
  assert.equal((await applyDifference(delta, store)).written, 2);
  await rm(join(next, "site", oldPage));
  assert.equal((await applyDifference(delta, store)).written, 0); // Verified remote already current.
});

test("conditional write catches a race after staging assets and can resume", async t => {
  const { previous, next, store, data } = await fixture(t);
  const delta = await difference(next, previous);
  const guarded = { ...store, put(input) {
    if (input.Key === oldPage) data.get(oldPage).ETag = '"different"';
    store.put(input);
  } };
  await assert.rejects(applyDifference(delta, guarded), /concurrent write/);
  assert.equal(data.get(oldPage).Body[0].toString(), "old");
  assert.deepEqual(await applyDifference(delta, store), { verified: 2, written: 1, removed: 0 });
});

test("failed asset readback keeps existing pages live", async t => {
  const { previous, next, store, data, events } = await fixture(t);
  const corrupting = { ...store, put(input) {
    store.put(input);
    if (input.Key === asset) data.get(asset).ContentEncoding = "gzip";
  } };
  await assert.rejects(applyDifference(await difference(next, previous), corrupting), /Remote headers differ/);
  assert(!events.includes("put " + oldPage));
});

test("a research-only edit preserves the release and only transfers changed HTML", async t => {
  const root = await mkdtemp(join(tmpdir(), "patch-"));
  t.after(() => rm(root, {recursive:true, force:true}));
  const stage = join(root, "full");
  const objects = [];
  for (const [file, text] of [
    ["index.html", '<link rel="canonical" href="https://example.org/">'],
    ["research/index.html", "old"], ["tablets/a/index.html", "retained"],
    ["assets/corpus/data/search/index.json", "{}"],
  ]) {
    const path = join(stage,"site",file);
    await mkdir(join(path,".."), {recursive:true});
    await writeFile(path,text);
    objects.push({file,...objectOf("main",file,"corpus"),bytes:text.length,
      sha256:createHash("sha256").update(text).digest("hex")});
  }
  await writeFile(join(stage,"manifest.json"), JSON.stringify({id:"main",assets:"corpus",downloads:"bundle",objects}));
  const render = href => async ({outDir,assetPrefix}) => {
    assert.equal(assetPrefix, "/assets/corpus");
    await mkdir(join(outDir,"research"), {recursive:true});
    await writeFile(join(outDir,"research/index.html"), '<a href="' + href + '">Tablet</a>');
  };
  const edit = join(root,"edit"), repeat = join(root,"repeat");
  await patchResearch(stage,edit,render("/tablets/a/"));
  assert.deepEqual((await difference(edit,stage)).changes.map(c => c.row.file), ["research/index.html"]);
  await patchResearch(edit,repeat,render("/tablets/a/"));
  assert.equal((await difference(repeat,edit)).changes.length, 0);
  await assert.rejects(patchResearch(stage,join(root,"bad"),render("/missing/")), /Broken research links/);
});

test("home and guide edits pin the release and can be rolled back from the next patch", async t => {
  const release = JSON.stringify({release:"v1"});
  const {previous,store,data} = await fixture(t, {
    "index.html":base["index.html"], "research/index.html":"old", "guide/index.html":'<h1 id="verify">Guide</h1>',
    "downloads/v1/release.json":release, "downloads/v1.a/SHA256SUMS":"same", "read/index.html":"Read",
  });
  const dir = join(previous, "..");
  const inputs = {CUNEIFORM_RELEASE:dir, CUNEIFORM_READER_DIR:dir};
  const render = async ({outDir, guide}, anchor = true) => {
    assert.deepEqual(guide,{release:dir, reader:dir, browser:dir});
    await mkdir(join(outDir,"guide"), {recursive:true});
    await writeFile(join(outDir,"index.html"),base["index.html"] + "edited");
    await writeFile(join(outDir,"guide/index.html"),anchor ? '<a id="verify" href="/">Home</a>' : "Home");
  };
  const patch = name => patchResearch(previous,join(dir,name),render,inputs);
  await writeFile(join(dir,"release.json"),release + " ");
  await assert.rejects(patch("bad-release"),/Wrong release/);
  await writeFile(join(dir,"release.json"),release);
  await writeFile(join(dir,"SHA256SUMS"),"changed");
  await assert.rejects(patch("bad-downloads"),/Wrong Reader/);
  await writeFile(join(dir,"SHA256SUMS"),"same");
  await assert.rejects(patch("no-browser"),/CUNEIFORM_BROWSER_DIR/);
  inputs.CUNEIFORM_BROWSER_DIR = dir;
  await assert.rejects(patchResearch(previous,join(dir,"bad-id"),args => render(args,false),inputs), /Removed anchor guide.*#verify/);
  await patch("guide");
  const edit = join(dir,"guide");
  const delta = await difference(edit,previous);
  assert.deepEqual(delta.changes.map(c => c.row.file), ["index.html","guide/index.html"]);
  await applyDifference(delta,store);
  const research = join(dir,"research");
  await patchResearch(edit,research,async ({outDir}) => {
    await mkdir(join(outDir,"research"), {recursive:true});
    await writeFile(join(outDir,"research/index.html"),"revised");
  });
  await applyDifference(await difference(research,edit),store);
  await applyDifference(await difference(edit,research),store);
  await applyDifference(await difference(previous,edit),store);
  assert.equal(data.get(oldPage).Body[0].toString(),"old");
  assert.equal(data.get("index.html").Body[0].toString(),base["index.html"]);
  assert.equal(data.get("guide/index.html").Body[0].toString(),'<h1 id="verify">Guide</h1>');
});

test("sparse updates cannot cross unrelated edits or replace release data", async t => {
  const {next, previous, stage} = await fixture(t);
  const independent = await stage({...base, "index.html":base["index.html"] + "new"},"guide");
  await assert.rejects(difference(next,independent), /mixed patches/);
  await assert.rejects(difference(independent,next), /mixed patches/);
  for (const field of ["assets", "downloads"]) {
    const changed = await stage(base,true,"a",{[field]:"other"});
    await assert.rejects(difference(changed,previous), /Sparse update changed/);
  }
  const extra = await stage({...base, "data/tablets/a.json":"{}"},true);
  await assert.rejects(difference(extra,previous), /changed release data/);
  await assert.rejects(difference(extra,previous,previous), /does not inherit/);
  assert.equal((await difference(await stage({...base, "data/tablets/a.json":"{}"}),previous)).changes.length,1);
});

test("full updates add routes before linking, retire only obsolete pages and reverse across IDs", async t => {
  const { stage, previous, store, data, events } = await fixture(t);
  const added = "about/index.html";
  const next = await stage({ "index.html":base["index.html"]+"new", [added]:"new", [asset]:"css" }, false, "b");
  const delta = await difference(next,previous);
  assert.deepEqual(delta.removed.map(r=>r.key),[oldPage]);
  assert.equal(delta.retained,2);
  const forward = {verified:4,written:3,removed:1};
  assert.deepEqual(await applyDifference(delta,store), forward);
  assert.deepEqual(events.filter(e=>!e.startsWith("get ")),
    ["put "+asset,"put "+added,"put index.html","delete "+oldPage]);
  assert.deepEqual(await checkDifference(delta,store),{verified:4});
  assert(!data.has(oldPage));
  assert(data.has("downloads/v1/SHA256SUMS") && data.has("_astro/old.css"));
  assert.deepEqual(await applyDifference(delta,store),{verified:4,written:0,removed:0});
  events.length = 0;
  const reverse = await difference(previous,next);
  await applyDifference(reverse,store);
  assert.deepEqual(events.filter(e=>!e.startsWith("get ")),["put "+oldPage,"put index.html","delete "+added]);
  assert.equal(data.get(oldPage).Body[0].toString(),"old");
  assert(data.has(asset));
  await checkDifference(reverse,store);
});

test("interrupted writes keep old routes; already added or deleted pages can be resumed", async t => {
  const { stage, previous, store, data } = await fixture(t);
  const next = await stage({"index.html":base["index.html"]+"!", "new/index.html":"added"});
  const delta = await difference(next,previous);
  await assert.rejects(applyDifference(delta,{...store,put(input){
    if (input.Key==="index.html") throw Error("interrupted");
    store.put(input);
  }}),/interrupted/);
  assert(data.has(oldPage) && data.has("new/index.html"));
  await assert.rejects(applyDifference(delta,{...store,delete(){
    throw Error("offline");
  }}),/offline/);
  await assert.rejects(checkDifference(delta,store), /Obsolete page/);
  await assert.rejects(applyDifference(delta,{...store,delete(input){
    store.delete(input);
    throw Error("lost response");
  }}),/lost response/);
  assert.deepEqual(await applyDifference(delta,store),{verified:3,written:0,removed:0});
});

test("retirement checks the old content, headers and ETag before and after writes", async t => {
  const { stage, previous, store, data, events } = await fixture(t);
  const next = await stage({"index.html":base["index.html"]+"!"});
  const delta = await difference(next,previous);
  const original=data.get(oldPage);
  for (const bad of [{Body:[Buffer.from("bad")]},{ETag:"*"},{ContentType:"application/json"}]) {
    data.set(oldPage,{...original,...bad});
    await assert.rejects(applyDifference(delta,store),/previous page|strong ETag|headers differ/);
  }
  assert(events.every(e=>e.startsWith("get ")));
  data.set(oldPage,original);
  await assert.rejects(applyDifference(delta,{...store,put(input){
    store.put(input);
    data.set(oldPage,{...original,ETag:'"new"'});
  }}),/Page changed/);
  await assert.rejects(applyDifference(delta,{...store,delete(input){
    data.set(oldPage,original);
    store.delete(input);
  }}),/concurrent delete/);
  await assert.rejects(applyDifference(delta,{...store,delete(){}}),/Obsolete page/);
  assert(data.has(oldPage));
});

test("a full stage supersedes a sparse one and its original supplies missing rollback files", async t => {
  const extra="tablets/a/index.html";
  const old={...base,[extra]:"before"};
  const { stage, previous, store, data }=await fixture(t,old);
  const patch=await stage({...old,[oldPage]:"patch"},true);
  await rm(join(patch,"site",extra));
  await applyDifference(await difference(patch,previous),store);
  const next=await stage({"index.html":base["index.html"],"other/index.html":"other"},false,"b");
  await applyDifference(await difference(next,patch),store);
  await assert.rejects(difference(patch,next), /Sparse update/);
  await assert.rejects(difference(patch,next,await stage({...old,[extra]:"wrong"})), /does not inherit/);
  const rollback=await difference(patch,next,previous);
  await applyDifference(rollback,store);
  await checkDifference(rollback,store);
  assert.equal(data.get(extra).Body[0].toString(),"before");
  assert.equal(data.get(oldPage).Body[0].toString(),"patch");
  assert(!data.has("other/index.html"));
});

test("HTML gzip preserves decoded hashes through initial upload, changes and rollback", async t => {
  const files = { ...base, [oldPage]: "clay".repeat(1024) };
  const { previous, stage, store, data } = await fixture(t, files);
  assert.equal(data.get(oldPage).ContentEncoding, "gzip");
  assert.equal(data.get(oldPage).ContentType, "text/html; charset=utf-8");
  assert(data.get(oldPage).Body[0].length < 512);
  await transfer(previous, await plan(previous), store, false);
  const next = await stage({ ...files, [oldPage]: "other".repeat(1024) });
  await applyDifference(await difference(next, previous), store);
  await applyDifference(await difference(previous, next), store);
  await transfer(previous, await plan(previous), store, false);
  delete data.get(oldPage).ContentEncoding;
  await assert.rejects(transfer(previous, await plan(previous), store, false), /bytes differ/);
});
