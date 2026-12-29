// Refresh the compact browser tables from the published Explorer corpus.
// The Reader model archive alone does not include these validation results.
const fs=require('node:fs');
const path=require('node:path');
const snapshot=path.join(__dirname,'calibration-1.0.json');
function valid(values,strict){
  return Array.isArray(values)&&values.length>0&&values.every((v,i)=>
    Number.isFinite(v)&&v>=0&&v<=1&&(!i||(strict?v>values[i-1]:v>=values[i-1])));
}
function tables(info,chosen){
  if(info.release!=='1.0')throw Error('Expected Explorer 1.0 calibration');
  return Object.fromEntries(chosen.map(code=>{
    const {edges,p}=info.periods[code]?.calibration??{};
    if(!valid(edges,true)||!valid(p,false)||edges.length!==p.length)
      throw Error('Missing or invalid sign calibration for '+code);
    return [code,{calibration:{edges,p}}];
  }));
}
if(require.main===module){
  const info=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
  const periods=tables(info,['ach','lb','mb','na','nb','oa','oakk','ob','ur3']);
  for(const code of Object.keys(periods)){
    if(info.periods[code].model!=='Cuneiform Reader-1.0')throw Error('Unexpected reader for '+code);
  }
  fs.writeFileSync(snapshot,JSON.stringify({release:info.release,periods})+'\n');
}
module.exports=tables;
