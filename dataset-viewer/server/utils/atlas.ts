import { existsSync, readFileSync } from 'node:fs'
import { open, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { spawn } from 'node:child_process'

const DEFAULT_DATASET_URL = 'https://atlas.methil.group/datasets/sprite-pixelart-dataset'
const ROOT = resolve(process.cwd(), '..')
const hydrationTasks = new Map<string, Promise<void>>()

export function atlasDatasetUrl() {
  return process.env.ATLAS_DATASET_URL?.trim() || DEFAULT_DATASET_URL
}

export function atlasRevision() {
  const configured = process.env.ATLAS_REVISION?.trim()
  if (configured) return configured
  for (const path of [resolve(process.cwd(), 'data/atlas_revision.txt'), resolve(process.cwd(), 'datasets/atlas/revision.txt')]) {
    try { return readFileSync(path, 'utf8').trim() || 'main' } catch {}
  }
  return 'main'
}

export function atlasDatasetRoot() {
  const configured = process.env.ATLAS_DATASET_DIR?.trim()
  if (configured) return resolve(process.cwd(), configured)

  const candidates = [
    resolve(ROOT, 'notebook/dataset/atlas_work/sprite-pixelart-dataset'),
    resolve(ROOT, 'notebook/dataset/taxonomy/lfm3_work/atlas_dataset')
  ]
  return candidates.find(path => existsSync(resolve(path, '.git'))) || candidates[0]!
}

export function atlasDatasetIdentity() {
  const url = new URL(atlasDatasetUrl())
  if (url.protocol !== 'https:' || url.hostname !== 'atlas.methil.group') {
    throw createError({ statusCode: 500, statusMessage: 'ATLAS_DATASET_URL doit pointer vers atlas.methil.group en HTTPS.' })
  }
  const match = url.pathname.match(/^\/datasets\/([^/]+)\/?$/)
  if (!match) throw createError({ statusCode: 500, statusMessage: 'ATLAS_DATASET_URL doit être une page /datasets/<nom>.' })
  return { origin: url.origin, repo: decodeURIComponent(match[1]!) }
}

function safeDatasetPath(value: string) {
  const normalized = value.replaceAll('\\', '/')
  if (!normalized.startsWith('data/') || normalized.startsWith('/') || normalized.split('/').some(part => !part || part === '.' || part === '..')) {
    throw createError({ statusCode: 400, statusMessage: 'Chemin Atlas invalide.' })
  }
  return normalized
}

function isLfsPointer(bytes: Buffer) {
  return bytes.subarray(0, 42).toString('utf8').startsWith('version https://git-lfs.github.com/spec/v1')
}

function isPng(bytes: Buffer) {
  return bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))
}

async function hydrateWithGitLfs(relativePath: string) {
  const root = atlasDatasetRoot()
  if (!existsSync(resolve(root, '.git'))) return false
  const key = `${root}:${relativePath}`
  let task = hydrationTasks.get(key)
  if (!task) {
    task = new Promise<void>((resolveTask, rejectTask) => {
      const candidates = process.platform === 'win32' ? [['py', '-3']] : [['python3'], ['python']]
      let candidateIndex = 0
      const runNext = () => {
        const candidate = candidates[candidateIndex++]
        if (!candidate) {
          rejectTask(new Error('Python 3 is required to hydrate Atlas images.'))
          return
        }
        const [command, ...prefix] = candidate
        const child = spawn(command!, [...prefix, resolve(process.cwd(), 'scripts/hydrate_atlas_file.py'), relativePath], {
          cwd: process.cwd(),
          env: process.env,
          stdio: 'ignore',
          windowsHide: true
        })
        child.once('error', error => error.code === 'ENOENT' ? runNext() : rejectTask(error))
        child.once('exit', code => code === 0 ? resolveTask() : rejectTask(new Error(`Git LFS exited with code ${code}.`)))
      }
      runNext()
    }).finally(() => hydrationTasks.delete(key))
    hydrationTasks.set(key, task)
  }
  await task
  return true
}

export async function readAtlasImage(path: string) {
  const relativePath = safeDatasetPath(path)
  if (!/\.png$/i.test(relativePath)) throw createError({ statusCode: 400, statusMessage: 'Seules les images PNG sont prises en charge.' })

  const localPath = resolve(atlasDatasetRoot(), relativePath)
  const root = resolve(atlasDatasetRoot())
  if (!localPath.startsWith(`${root}/`)) throw createError({ statusCode: 400, statusMessage: 'Chemin Atlas invalide.' })

  if (existsSync(localPath)) {
    const first = await readFilePrefix(localPath)
    if (!isLfsPointer(first) && isPng(first)) return { bytes: await readFile(localPath), contentType: 'image/png' }
  }

  try {
    const hydrated = await hydrateWithGitLfs(relativePath)
    if (hydrated && existsSync(localPath)) {
      const bytes = await readFile(localPath)
      if (!isLfsPointer(bytes) && isPng(bytes)) return { bytes, contentType: 'image/png' }
    }
  } catch {
    // A configured Atlas API token can still serve the file below.
  }

  const token = process.env.ATLAS_TOKEN?.trim()
  if (!token) throw createError({ statusCode: 503, statusMessage: 'Image non présente dans le cache Atlas. Vérifie l’accès Git LFS ou configure ATLAS_TOKEN pour le chargement distant.' })

  const { origin, repo } = atlasDatasetIdentity()
  const query = new URLSearchParams({ ref: atlasRevision(), path: relativePath })
  const response = await fetch(`${origin}/api/repos/${encodeURIComponent(repo)}/raw?${query}`, {
    headers: { Authorization: `Bearer ${token}` },
    redirect: 'follow',
    signal: AbortSignal.timeout(60_000)
  })
  if (!response.ok) {
    const statusCode = response.status === 401 || response.status === 403 ? 503 : response.status === 404 ? 404 : 502
    throw createError({ statusCode, statusMessage: response.status === 401 || response.status === 403
      ? 'Accès Atlas refusé : vérifie ATLAS_TOKEN ou l’accès du compte.'
      : 'Atlas ne peut pas fournir cette image source.' })
  }
  const bytes = Buffer.from(await response.arrayBuffer())
  if (isLfsPointer(bytes) || !isPng(bytes)) throw createError({ statusCode: 404, statusMessage: 'Atlas ne fournit pas les octets PNG de cette image.' })
  return { bytes, contentType: response.headers.get('content-type') || 'image/png' }
}

async function readFilePrefix(path: string) {
  const file = await open(path, 'r')
  try {
    const buffer = Buffer.alloc(96)
    const { bytesRead } = await file.read(buffer, 0, buffer.length, 0)
    return buffer.subarray(0, bytesRead)
  } finally {
    await file.close()
  }
}
