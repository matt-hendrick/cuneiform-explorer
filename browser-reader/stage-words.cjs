/** Called from stage.cjs after choosing the same periods as the sign reader. */
const fs = require('node:fs');
const path = require('node:path');

module.exports = function stageWords({chosen, assets, put, copy, text}) {
  const {version,vocab,periods} = JSON.parse(fs.readFileSync(path.join(assets,'words.json'),'utf8'));
  if (version !== '1.0') throw Error('Use Reader 1.0 word models.');
  function include(asset, file) {
    if (asset?.file !== file || !/^[a-f0-9]{64}$/.test(asset.sha256) ||
        !Number.isSafeInteger(asset.bytes) || asset.bytes < 1) throw Error('Invalid asset '+file);
    copy(assets, file, asset.sha256);
  }
  include(vocab, 'words-vocab.json');
  const selected = {};
  for (const code of chosen) {
    if (!/^[a-z0-9]+$/.test(code) || !Object.hasOwn(periods,code)) throw Error('Missing word model '+code);
    const record = periods[code];
    include(record.table, 'words-'+code+'.json');
    if (record.network) include(record.network, 'words-'+code+'.onnx');
    selected[code] = record;
  }
  const release = {version, vocab, periods:selected};
  put('words.js', 'const wordRelease='+JSON.stringify(release)+';\n'+text('model-files.js')+text('words.js'));
};
