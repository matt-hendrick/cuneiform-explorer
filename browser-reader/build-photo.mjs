// Bundle the Explorer's shared photo panel (website/src/client/photo-panel.ts) and copy its styles, so the Reader
// zooms, pans, draws and links marks with the same code and look as the tablet page. Outputs are generated, not
// committed: photo-panel.js and photo-panel.css beside this file.
import {copyFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {rolldown} from 'rolldown';
const here=p=>fileURLToPath(new URL(p,import.meta.url));
const app=await rolldown({input:here('../website/src/client/photo-panel.ts'),platform:'browser'});
try {
  await app.write({file:here('photo-panel.js'),format:'esm'});
} finally {await app.close()}
copyFileSync(here('../website/src/styles/photo-panel.css'),here('photo-panel.css'));
