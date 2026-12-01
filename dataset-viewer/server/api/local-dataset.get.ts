import { readFile, stat } from 'node:fs/promises'
import { resolve } from 'node:path'
import { existsSync } from 'node:fs'

type LocalImage = { path: string; caption: string; folder: string; name: string }

const indexCandidates = [
  resolve(process.cwd(), 'datasets/atlas/viewer-index.json'),
  resolve(process.cwd(), 'data/atlas_viewer_index.json')
]
let indexPromise: Promise<LocalImage[]> | null = null
let indexMtime = -1

async function loadIndex(): Promise<LocalImage[]> {
  const indexPath = indexCandidates.find(existsSync) || indexCandidates[0]!
  const mtime = (await stat(indexPath)).mtimeMs
  if (!indexPromise || mtime !== indexMtime) {
    indexMtime = mtime
    indexPromise = readFile(indexPath, 'utf8')
      .then((content) => JSON.parse(content) as LocalImage[])
      .catch((error) => {
        indexPromise = null
        throw error
      })
  }
  return indexPromise
}

export default defineEventHandler(async (event) => {
  const query = getQuery(event)
  const offset = Math.max(0, Number.parseInt(String(query.offset ?? '0'), 10) || 0)
  const length = Math.min(100, Math.max(1, Number.parseInt(String(query.length ?? '100'), 10) || 100))
  const term = typeof query.query === 'string' ? query.query.trim().toLocaleLowerCase() : ''

  try {
    const images = await loadIndex()
    const matches = term
      ? images.filter((image) => `${image.caption} ${image.folder} ${image.name} ${image.path}`.toLocaleLowerCase().includes(term))
      : images
    const features = [
      { name: 'image', type: { _type: 'Image' } },
      { name: 'caption', type: { dtype: 'string', _type: 'Value' } },
      { name: 'folder', type: { dtype: 'string', _type: 'Value' } },
      { name: 'filename', type: { dtype: 'string', _type: 'Value' } }
    ]
    return {
      dataset: process.env.ATLAS_DATASET_URL || 'https://atlas.methil.group/datasets/sprite-pixelart-dataset',
      source: 'atlas',
      features,
      rows: matches.slice(offset, offset + length).map((image, index) => ({
        row_idx: offset + index,
        row: {
          image: { src: `/api/local-dataset/image?path=${encodeURIComponent(image.path)}` },
          caption: image.caption,
          folder: image.folder,
          filename: image.name
        }
      })),
      num_rows_total: matches.length,
      num_rows_per_page: length
    }
  } catch {
    throw createError({ statusCode: 404, statusMessage: 'Index Atlas indisponible. Lance npm run atlas:sync depuis dataset-viewer.' })
  }
})
