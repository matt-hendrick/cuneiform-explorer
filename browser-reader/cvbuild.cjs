/** Compile the pinned OpenCV Emscripten bindings at build time, so production never needs JS eval. */
const fs=require('node:fs');
process.chdir(__dirname);
const input=fs.readFileSync('node_modules/@techstark/opencv-js/dist/opencv.js','utf8');
if((input.match(/new Function\(/g)||[]).length!==2)throw Error('Unexpected OpenCV build');
const parts=new Map();
function capture(args,body){
  const signature=JSON.stringify([args,body]);
  parts.set(signature,'function('+args.join(',')+'){\n'+body+'\n}');
  return new Function(args,body);
}
const instrumented=input.replaceAll('new Function(','capture(');
const mod={exports:{}};
new Function('module','require','exports','__dirname','capture',instrumented)(mod,require,mod.exports,__dirname,capture);
Promise.resolve(mod.exports).then(cv=>{
  const m=new cv.Mat(1,1,cv.CV_32F);
  void m.data;void m.data32F;void m.data64F;void m.data32S;m.delete();
  const n=parts.size;
  if(!n||!cv.CLAHE)throw Error('Bindings not found');
  const lookup='const bindings=new Map([\n'+Array.from(parts,([k,v])=>'['+JSON.stringify(k)+','+v+']').join(',\n')+']);\n';
  const loader='function staticInvoker(args,body){const f=bindings.get(JSON.stringify([args,body]));if(!f)throw Error("Uncompiled OpenCV binding");return f;}\n';
  const output='/* OpenCV.js with precompiled Emscripten invokers */\n(function(){\n'+lookup+loader+input.replaceAll('new Function(','staticInvoker(')+'\n})();\n';
  fs.writeFileSync('cv-static.js',output);
  console.log('Static invokers',n,'bytes',output.length);
});
