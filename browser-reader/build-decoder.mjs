import {rolldown} from 'rolldown';
const app=await rolldown({input:'decoder/index.ts',platform:'browser'});
try {
  await app.write({file:'decoder.js',format:'iife',name:'SignDecoder'});
} finally {await app.close()}
