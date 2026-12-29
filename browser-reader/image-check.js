/* Read dimensions before sending a file to the browser decoder. Reject animation
   so the frame seen beside a reading stays the frame used by the model. */
const invalid = () => { throw Error('Choose a JPEG, PNG or WebP photograph.'); };
const animated = () => { throw Error('Choose a still photograph. Animated images cannot be read.'); };
const str = (b,i,n) => String.fromCharCode(...b.subarray(i,i+n));

function jpeg(b,v) {
  if (b[0] !== 255 || b[1] !== 216) invalid();
  let i=2;
  while (i+4<=b.length) {
    if (b[i++] !== 255) invalid();
    while (b[i] === 255) i++;
    const kind=b[i++];
    if (kind===0xda || kind===0xd9 || i+2>b.length) invalid();
    const n=v.getUint16(i);
    if (n<2 || i+n>b.length) invalid();
    if ((kind>=0xc0 && kind<=0xcf) && ![0xc4,0xc8,0xcc].includes(kind)) {
      if (n<8) invalid();
      return [v.getUint16(i+5),v.getUint16(i+3)];
    }
    i+=n;
  }
  invalid();
}

function png(b,v) {
  if (b.length<33 || v.getUint32(0)!==0x89504e47 || v.getUint32(4)!==0x0d0a1a0a ||
      v.getUint32(8)!==13 || str(b,12,4)!=='IHDR') invalid();
  for (let i=33;i+8<=b.length;i+=12+v.getUint32(i)) {
    const chunk=str(b,i+4,4);
    if (chunk==='acTL' || chunk==='fcTL') animated();
    if (chunk==='IDAT') return [v.getUint32(16),v.getUint32(20)];
  }
  invalid();
}

function webp(b,v) {
  if (b.length<30 || str(b,0,4)!=='RIFF' || str(b,8,4)!=='WEBP') invalid();
  const bits=v.getUint32(21,true);
  switch(str(b,12,4)) {
    case 'VP8X':
      if (b[20]&2) animated();
      return [(v.getUint32(24,true)&0xffffff)+1,(v.getUint32(26,true)>>>8)+1];
    case 'VP8L':
      if (b[20]!==0x2f) invalid();
      return [(bits&0x3fff)+1,((bits>>>14)&0x3fff)+1];
    case 'VP8 ':
      if (v.getUint16(23)!==0x9d01 || b[25]!==0x2a) invalid();
      return [v.getUint16(26,true)&0x3fff,v.getUint16(28,true)&0x3fff];
    default: invalid();
  }
}

export async function checkImage(file) {
  if (file.size>32*1024*1024) throw Error('Choose a file under 32 MB.');
  const parser=new Map([['image/jpeg',jpeg],['image/png',png],['image/webp',webp]]).get(file.type);
  if (!parser || file.size<10) invalid();
  const header=await file.slice(0,1024*1024).arrayBuffer();
  const [w,h]=parser(new Uint8Array(header),new DataView(header));
  if (w<32 || h<32 || Math.max(w,h)>6*Math.min(w,h)) throw Error('Choose a closer view of one tablet.');
  if (w*h>16e6) throw Error('Crop the image to under 16 megapixels.');
  return {w,h};
}
