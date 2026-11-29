// Run every example do-file inside Pyodide (same engine as the browser) and save the Results text.
// usage: node runall.mjs <outdir> [filter]
import { loadPyodide } from 'pyodide';
import fs from 'fs';
import path from 'path';

import { fileURLToPath } from 'url';
const SW = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const outdir = process.argv[2];
const filt = process.argv[3] || '';
fs.mkdirSync(outdir, { recursive: true });
const py = await loadPyodide({ stdout: () => {}, stderr: () => {} });
await py.loadPackage(['numpy', 'scipy', 'pandas', 'matplotlib', 'sympy'], { messageCallback: () => {} });
py.unpackArchive(new Uint8Array(fs.readFileSync(path.join(SW, 'py.zip'))), 'zip', { extractDir: '/home/pyodide/lib' });
py.FS.mkdirTree('/examples/data');
for (const f of fs.readdirSync(path.join(SW, 'examples/data'))) {
  py.FS.writeFile('/examples/data/' + f, new Uint8Array(fs.readFileSync(path.join(SW, 'examples/data', f))));
}
py.runPython(`
import sys, os
sys.path.insert(0, '/home/pyodide/lib')
import matplotlib
matplotlib.use('Agg')
`);
const dos = fs.readdirSync(path.join(SW, 'examples/do')).filter((f) => f.endsWith('.do') && f.includes(filt)).sort();
for (const f of dos) {
  const b = f.replace(/\.do$/, '');
  py.globals.set('_src', fs.readFileSync(path.join(SW, 'examples/do', f), 'utf8'));
  py.globals.set('_wd', '/w_' + b);
  let out;
  try {
    out = py.runPython(`
import time, shutil
os.makedirs(_wd, exist_ok=True)
for _f in os.listdir('/examples/data'):
    pass
from stata import Interp
ip = Interp(workdir=_wd)
t = time.time()
rc = ip.run(_src)
ip.out.text() + f'\\n#### rc={rc} time={time.time()-t:.1f}s'
`);
  } catch (e) {
    out = 'PYODIDE EXCEPTION: ' + String(e).slice(0, 2000);
  }
  fs.writeFileSync(path.join(outdir, b + '.txt'), out);
  console.log(b, (out.match(/#### rc=\S+ time=\S+/) || ['?'])[0]);
}
