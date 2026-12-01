import { readFileSync } from 'node:fs'
import { parseEnv } from 'node:util'
import { spawnSync, spawn } from 'node:child_process'

try {
  const envFile = parseEnv(readFileSync('.env', 'utf8'))
  for (const [key, value] of Object.entries(envFile)) process.env[key] ??= value.trim()
} catch (error) {
  if (error.code !== 'ENOENT') {
    console.error('Le fichier dataset-viewer/.env est invalide.')
    process.exit(1)
  }
}

console.log('Synchronisation de l’index Atlas via SSH…')
const python = process.platform === 'win32' ? 'py' : 'python3'
const prefix = process.platform === 'win32' ? ['-3'] : []
const sync = spawnSync(python, [...prefix, 'scripts/sync_atlas_dataset.py'], { stdio: 'inherit', env: process.env })
if (sync.status !== 0) {
  console.error('Échec de la synchronisation Atlas. Vérifie que le dépôt est accessible en SSH et que Git LFS est installé.')
  process.exit(sync.status || 1)
}
if (process.argv[2] === 'sync') process.exit(0)
const mode = process.argv[2] === 'preview' ? 'preview' : 'dev'
const child = spawn('node', ['node_modules/nuxt/bin/nuxt.mjs', mode, ...process.argv.slice(3)], { stdio: 'inherit', env: process.env })
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => child.kill(signal))
child.on('exit', (code, signal) => process.exit(code ?? (signal ? 1 : 0)))
child.on('error', () => { console.error('Impossible de démarrer Nuxt.'); process.exit(1) })
