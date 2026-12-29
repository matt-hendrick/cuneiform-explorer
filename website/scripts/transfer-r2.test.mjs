import { test } from "node:test";
import { patchResearch } from "./patch-research.mjs";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { objectOf } from "./r2.mjs";
import { spawnSync } from "node:child_process";
import { plan, transfer, difference, applyDifference } from "./transfer-r2.mjs";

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
      assert(!data.has(Key));
      if (interrupt && Key.endsWith(".gz")) throw Error("offline");
      data.set(Key, { ...headers, Body: [Body] });
    },
  };
  await assert.rejects(transfer(dir, next, store, false), /Missing remote/);
  assert.equal(data.size, 0);
  await assert.rejects(transfer(dir, next, store, true), /offline/);
  interrupt = false;
  assert.deepEqual(await transfer(dir, next, store, true), { verified: 3, written: 1 });
  assert.deepEqual(await transfer(dir, next, store, false), { verified: 3, written: 0 });
  const index = data.get("assets/b/data/1.bin.gz");
  assert.equal(index.ContentType, "application/gzip");
  index.ContentEncoding = "gzip";
  await assert.rejects(transfer(dir, next, store, true), /headers differ/);
  delete index.ContentEncoding;
  index.Body = [Buffer.from("stale")];
  await assert.rejects(transfer(dir, next, store, true), /bytes differ/);
});

const oldPage = "pages/a/research/index.html";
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

test("same-slot sparse update, check and rollback touch only the difference", async t => {
  const { previous, next, store, data, events } = await fixture(t);
  const delta = await difference(next, previous);
  const changed = { objects: delta.changes.map(c => c.row) };
  assert.equal(delta.retained, 1);
  assert.deepEqual(await applyDifference(delta, store), { verified: 2, written: 2 });
  assert.deepEqual(events.slice(0, 2).sort(), ["get " + asset, "get " + oldPage]);
  assert.deepEqual(events.slice(2), ["put " + asset, "get " + asset, "put " + oldPage, "get " + oldPage]);
  assert.deepEqual(await applyDifference(delta, store), { verified: 2, written: 0 });
  assert.deepEqual(await transfer(next, changed, store, false), { verified: 2, written: 0 });
  assert.deepEqual(await applyDifference(await difference(previous, next), store), { verified: 2, written: 1 });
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
  await assert.rejects(difference(await stage(base, false, "b"), previous), /Different page slots/);
  await assert.rejects(difference(await stage({ ...base, "index.html": "bad" }), previous), /origins/);
  await assert.rejects(difference(await stage({ ...base, "index.html": base["index.html"] + "!" }), next), /outside scoped/);
  await assert.rejects(difference(await stage({ ...base, "_astro/old.css": "oops" }), previous), /Immutable/);
  const extra = await stage({ ...base, "extra/index.html": "extra" });
  await assert.rejects(difference(extra, previous), /Added page/);
  await assert.rejects(difference(previous, extra), /Removed page/);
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
  await writeFile(join(next, "site/research/index.html"), "damaged");
  const diff = spawnSync(process.execPath, [join(import.meta.dirname, "transfer-r2.mjs"), "diff", next, previous],
    {encoding:"utf8", env:{}});
  assert.notEqual(diff.status, 0);
  assert.match(diff.stderr, /Changed file/);
  await assert.rejects(applyDifference(delta, store), /Changed file/);
  assert(!events.some(e => e.startsWith("put ")));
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
  assert.deepEqual(await applyDifference(delta, store), { verified: 2, written: 1 });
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
    "downloads/v1/release.json":release, "downloads/v1.a/SHA256SUMS":"same",
  });
  const dir = join(previous, "..");
  const inputs = {CUNEIFORM_RELEASE:dir, CUNEIFORM_READER_DIR:dir};
  const render = async ({outDir, guide}, anchor = true) => {
    assert.deepEqual(guide,{release:dir, reader:dir});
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
  assert.equal(data.get("pages/a/index.html").Body[0].toString(),base["index.html"]);
  assert.equal(data.get("pages/a/guide/index.html").Body[0].toString(),'<h1 id="verify">Guide</h1>');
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
  await assert.rejects(difference(previous,extra), /changed release data/);
  assert.equal((await difference(await stage({...base, "data/tablets/a.json":"{}"}),previous)).changes.length,1);
});
