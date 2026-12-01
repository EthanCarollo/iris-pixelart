import { spawn } from 'node:child_process'
import { access, mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'

const projectRoot = process.cwd()
const datasetRoot = resolve(projectRoot, 'datasets', 'atlas')
const statusPath = resolve(datasetRoot, '.viewer-sync-status.json')
const indexPath = resolve(datasetRoot, 'viewer-index.json')

async function startSync() {
  const candidates = process.platform === 'win32'
    ? [['py', '-3'], ['python'], ['python3']]
    : [['python3'], ['python']]

  for (const [command, ...args] of candidates) {
    const child = spawn(command!, [...args, resolve(projectRoot, 'scripts', 'sync_atlas_dataset.py')], {
      cwd: projectRoot,
      env: process.env,
      detached: true,
      stdio: 'ignore',
      windowsHide: true
    })
    const error = await new Promise<NodeJS.ErrnoException | null>((resolveStart) => {
      child.once('spawn', () => resolveStart(null))
      child.once('error', resolveStart)
    })
    if (!error) {
      child.unref()
      return
    }
    if (error.code !== 'ENOENT') throw error
  }

  throw new Error('Python 3 est requis pour synchroniser Atlas. Vérifie qu’il est accessible dans le PATH.')
}

export default defineEventHandler(async (event) => {
  const syncRequested = getQuery(event).sync === '1'
  if (!syncRequested) {
    try {
      await access(indexPath)
      return { status: 'complete', message: 'L’index Atlas est déjà synchronisé.' }
    } catch {
      // Start a local index refresh below.
    }
  }

  try {
    const status = JSON.parse(await readFile(statusPath, 'utf8')) as { status?: string }
    if (['starting', 'fetching', 'indexing'].includes(status.status || '')) return status
  } catch {
    // No sync is active.
  }

  await mkdir(datasetRoot, { recursive: true })
  await writeFile(statusPath, JSON.stringify({ status: 'starting', done: 0, total: 0, message: 'Démarrage de la synchronisation Atlas' }), 'utf8')

  try {
    await startSync()
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Impossible de démarrer la synchronisation Atlas.'
    await writeFile(statusPath, JSON.stringify({ status: 'error', done: 0, total: 0, message }), 'utf8')
    return { status: 'error', done: 0, total: 0, message }
  }

  return { status: 'fetching', done: 0, total: 0, message: 'Synchronisation du dépôt Atlas par SSH' }
})
