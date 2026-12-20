/**
 * Frontend upload policy constants and client-side UX validation.
 * Mirrors `backend/app/core/supported_formats.py` and `MAX_UPLOAD_SIZE_BYTES` in `config.py`.
 * Backend validation remains authoritative for all security and content checks.
 */

export const SUPPORTED_EXTENSIONS = [
  '.pdf',
  '.docx',
  '.xlsx',
  '.csv',
  '.txt',
  '.md',
  '.markdown',
  '.png',
  '.jpg',
  '.jpeg',
] as const

export const SUPPORTED_FORMAT_LABELS = [
  'PDF',
  'DOCX',
  'XLSX',
  'CSV',
  'TXT',
  'Markdown (.md, .markdown)',
  'PNG',
  'JPG',
  'JPEG',
] as const

export const ACCEPT_FILE_TYPES = SUPPORTED_EXTENSIONS.join(',')

const DEFAULT_MAX_UPLOAD_SIZE_BYTES = 25 * 1024 * 1024 // 25 MiB matching backend default

export function getMaxUploadSizeBytes(): number {
  const configured = Number(import.meta.env.VITE_MAX_UPLOAD_SIZE_BYTES)
  if (Number.isFinite(configured) && configured > 0) {
    return configured
  }
  return DEFAULT_MAX_UPLOAD_SIZE_BYTES
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—'
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let value = bytes / 1024
  let unitIndex = 0
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024
    unitIndex += 1
  }
  return `${value.toFixed(1)} ${units[unitIndex]}`
}

export function extractNormalizedExtension(filename: string): string {
  const trimmed = filename.trim()
  const lastDot = trimmed.lastIndexOf('.')
  if (lastDot <= 0 || lastDot === trimmed.length - 1) {
    return ''
  }
  return trimmed.slice(lastDot).toLowerCase()
}

export function validateSelectedFile(
  file: File,
  existingQueueFilenames: Set<string>,
): string | null {
  const name = file.name?.trim() ?? ''
  if (!name) {
    return 'File must have a valid filename.'
  }
  if (name.includes('/') || name.includes('\\') || name.includes('..')) {
    return 'Filename contains invalid path characters.'
  }
  if (existingQueueFilenames.has(name.toLowerCase())) {
    return 'This file is already in the upload queue.'
  }

  const ext = extractNormalizedExtension(name)
  if (!ext || !(SUPPORTED_EXTENSIONS as readonly string[]).includes(ext)) {
    return `Unsupported file format${ext ? ` (${ext})` : ''}.`
  }

  if (file.size === 0) {
    return 'Empty files cannot be uploaded.'
  }

  const maxBytes = getMaxUploadSizeBytes()
  if (file.size > maxBytes) {
    return `File exceeds the maximum allowed size of ${formatBytes(maxBytes)}.`
  }

  return null
}
