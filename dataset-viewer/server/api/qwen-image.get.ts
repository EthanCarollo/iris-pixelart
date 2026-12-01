import { readAtlasImage } from '../utils/atlas'

export default defineEventHandler(async (event) => {
  const rawPath = getQuery(event).path
  if (typeof rawPath !== 'string') throw createError({ statusCode: 400, statusMessage: 'Chemin d’image absent.' })
  const path = rawPath.startsWith('data/') ? rawPath : `data/${rawPath}`
  const image = await readAtlasImage(path)
  setResponseHeader(event, 'Content-Type', image.contentType)
  setResponseHeader(event, 'Cache-Control', 'private, max-age=86400')
  return image.bytes
})
