// Shared by the sign and word workers. Count decoded model bytes, whether
// loaded from cache or the network. Runtime setup and inference have no total.
function modelLoader(refs,loaded=0){
  const total=refs.reduce((n,ref)=>n+ref.bytes,0);
  let last=-Infinity;
  return async ref=>{
    if(!refs.includes(ref)||!Number.isSafeInteger(ref.bytes)||ref.bytes<1)throw Error('Invalid model.');
    const response=await fetch(ref.file,{cache:'force-cache',credentials:'omit',mode:'same-origin',redirect:'error'});
    if(!response.ok||!response.body)throw Error('The Reader files are unavailable. Try again when online.');
    const stream=response.body.getReader(),bytes=new Uint8Array(ref.bytes);
    let offset=0;
    const mismatch='The downloaded Reader file does not match this version. Reload and try again.';
    while(true){
      const {value,done}=await stream.read();
      if(done)break;
      if(offset+value.length>bytes.length)throw Error(mismatch);
      bytes.set(value,offset);
      offset+=value.length;
      loaded+=value.length;
      const now=performance.now();
      if(loaded<total && now-last>=125){
        postMessage({event:'bytes',loaded,total});
        last=now;
      }
    }
    if(offset!==bytes.length)throw Error(mismatch);
    postMessage({event:'checking'});
    const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
    if(Array.from(hash,b=>b.toString(16).padStart(2,'0')).join('')!==ref.sha256)throw Error(mismatch);
    return bytes;
  };
}
