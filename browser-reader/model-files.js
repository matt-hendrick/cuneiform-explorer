// Shared by the sign and word workers. Count decoded model bytes, whether
// loaded from cache or the network. Runtime setup and inference have no total.
function modelLoader(refs,loaded=0){
  const total=refs.reduce((n,ref)=>n+ref.bytes,0);
  let last=-Infinity;
  return async ref=>{
    if(!refs.includes(ref)||!Number.isSafeInteger(ref.bytes)||ref.bytes<1)throw Error('Invalid model.');
    // Large networks can exceed the HTTP cache's per-file limit. Keep one
    // verified copy per network. The cache never sees photographs or results.
    let store;
    const key='/reader-networks/'+ref.file;
    if(ref.file==='det.onnx'||ref.file==='face.onnx'){
      try{
        store=await caches.open('reader-networks');
        const hit=await store.match(key);
        if(hit?.headers.get('X-Model-SHA256')===ref.sha256)return await read(hit,ref);
      }catch{
        // Storage may be disabled, evicted or damaged. Verify a fresh response below.
      }
    }
    const response=await fetch(ref.file,{cache:'force-cache',credentials:'omit',mode:'same-origin',redirect:'error'});
    const bytes=await read(response,ref);
    if(store){
      try{
        await store.put(key,new Response(bytes,{headers:{'X-Model-SHA256':ref.sha256}}));
      }catch{
        // A full cache does not prevent using the verified bytes in memory.
      }
    }
    return bytes;
  };
  async function read(response,ref){
    if(!response.ok||!response.body)throw Error('The Reader files are unavailable. Try again when online.');
    const stream=response.body.getReader(),bytes=new Uint8Array(ref.bytes);
    let offset=0;
    const mismatch='The downloaded Reader file does not match this version. Reload and try again.';
    while(true){
      const {value,done}=await stream.read();
      if(done)break;
      if(offset+value.length>bytes.length){void stream.cancel().catch(()=>{});throw Error(mismatch)}
      bytes.set(value,offset);
      offset+=value.length;
      const progress=loaded+offset;
      const now=performance.now();
      if(progress<total && now-last>=125){
        postMessage({event:'bytes',loaded:progress,total});
        last=now;
      }
    }
    if(offset!==bytes.length)throw Error(mismatch);
    postMessage({event:'checking'});
    const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
    if(Array.from(hash,b=>b.toString(16).padStart(2,'0')).join('')!==ref.sha256)throw Error(mismatch);
    loaded+=offset;
    return bytes;
  }
}
