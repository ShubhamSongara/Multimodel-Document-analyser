import { useEffect, useId, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  FileUp,
  RotateCcw,
  Trash2,
  UploadCloud,
} from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { uploadWorkspaceDocument } from '@/services/documentService'
import type { ApiError } from '@/types/api'
import type { DocumentItem } from '@/types/document'
import { cn } from '@/utils/cn'
import {
  ACCEPT_FILE_TYPES,
  SUPPORTED_FORMAT_LABELS,
  extractNormalizedExtension,
  formatBytes,
  getMaxUploadSizeBytes,
  validateSelectedFile,
} from '@/utils/uploadPolicy'

type QueueItemState = 'waiting' | 'uploading' | 'completed' | 'failed' | 'invalid'

interface UploadQueueItem {
  localId: string
  file: File
  extension: string
  state: QueueItemState
  progress: number
  errorMessage: string | null
  uploadedDocument: DocumentItem | null
}

interface DocumentUploadPanelProps {
  workspaceId: string
  workspaceName: string
  onUploadSuccess: (document: DocumentItem) => void
}

export function DocumentUploadPanel({
  workspaceId,
  workspaceName,
  onUploadSuccess,
}: DocumentUploadPanelProps) {
  const inputId = useId()
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const [queue, setQueue] = useState<UploadQueueItem[]>([])
  const [isDragOver, setIsDragOver] = useState(false)
  const [isUploadingBatch, setIsUploadingBatch] = useState(false)
  const [successNotice, setSuccessNotice] = useState<string | null>(null)

  // Clear queue and notices when switching workspaces.
  useEffect(() => {
    setQueue([])
    setSuccessNotice(null)
    setIsDragOver(false)
  }, [workspaceId])

  // Prevent unintended browser navigation if files are dropped outside the dropzone.
  useEffect(() => {
    const preventWindowDrop = (event: globalThis.DragEvent) => {
      event.preventDefault()
    }
    window.addEventListener('dragover', preventWindowDrop)
    window.addEventListener('drop', preventWindowDrop)
    return () => {
      window.removeEventListener('dragover', preventWindowDrop)
      window.removeEventListener('drop', preventWindowDrop)
    }
  }, [])

  function enqueueFiles(fileList: FileList | File[]) {
    const incoming = Array.from(fileList)
    if (incoming.length === 0) return

    setSuccessNotice(null)
    setQueue((prev) => {
      const existingNames = new Set(prev.map((item) => item.file.name.trim().toLowerCase()))
      const additions: UploadQueueItem[] = incoming.map((file) => {
        const validationError = validateSelectedFile(file, existingNames)
        const normalizedName = file.name.trim().toLowerCase()
        if (normalizedName) {
          existingNames.add(normalizedName)
        }
        const ext = extractNormalizedExtension(file.name)
        return {
          localId: `${file.name}-${file.size}-${crypto.randomUUID()}`,
          file,
          extension: ext ? ext.slice(1).toUpperCase() : 'FILE',
          state: validationError ? 'invalid' : 'waiting',
          progress: 0,
          errorMessage: validationError,
          uploadedDocument: null,
        }
      })
      return [...prev, ...additions]
    })
  }

  function handleFileInputChange(event: ChangeEvent<HTMLInputElement>) {
    if (event.target.files) {
      enqueueFiles(event.target.files)
    }
    event.target.value = ''
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    event.stopPropagation()
    setIsDragOver(false)
    if (event.dataTransfer?.files) {
      enqueueFiles(event.dataTransfer.files)
    }
  }

  function removeQueueItem(localId: string) {
    setQueue((prev) => prev.filter((item) => item.localId !== localId))
  }

  async function uploadSingleItem(item: UploadQueueItem): Promise<boolean> {
    setQueue((prev) =>
      prev.map((entry) =>
        entry.localId === item.localId
          ? { ...entry, state: 'uploading', progress: 0, errorMessage: null }
          : entry,
      ),
    )

    try {
      const createdDoc = await uploadWorkspaceDocument(
        workspaceId,
        item.file,
        (percent) => {
          setQueue((prev) =>
            prev.map((entry) =>
              entry.localId === item.localId ? { ...entry, progress: percent } : entry,
            ),
          )
        },
      )

      setQueue((prev) =>
        prev.map((entry) =>
          entry.localId === item.localId
            ? {
                ...entry,
                state: 'completed',
                progress: 100,
                errorMessage: null,
                uploadedDocument: createdDoc,
              }
            : entry,
        ),
      )
      onUploadSuccess(createdDoc)
      return true
    } catch (err) {
      const apiError = err as ApiError
      setQueue((prev) =>
        prev.map((entry) =>
          entry.localId === item.localId
            ? {
                ...entry,
                state: 'failed',
                progress: 0,
                errorMessage: apiError.message || 'Upload failed.',
              }
            : entry,
        ),
      )
      return false
    }
  }

  async function handleUploadAll() {
    if (isUploadingBatch) return
    const candidates = queue.filter((item) => item.state === 'waiting' || item.state === 'failed')
    if (candidates.length === 0) return

    setIsUploadingBatch(true)
    setSuccessNotice(null)
    let uploadedCount = 0

    try {
      for (const item of candidates) {
        const ok = await uploadSingleItem(item)
        if (ok) uploadedCount += 1
      }
      if (uploadedCount > 0) {
        setSuccessNotice(
          `${uploadedCount} document${uploadedCount === 1 ? '' : 's'} uploaded to ${workspaceName}.`,
        )
      }
    } finally {
      setIsUploadingBatch(false)
    }
  }

  const waitingCount = queue.filter(
    (item) => item.state === 'waiting' || item.state === 'failed',
  ).length
  const completedCount = queue.filter((item) => item.state === 'completed').length

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-base">
          <UploadCloud className="h-4 w-4 text-primary" aria-hidden="true" />
          <span>Upload Documents</span>
        </CardTitle>
        <CardDescription>
          Supported formats: {SUPPORTED_FORMAT_LABELS.join(', ')} (max{' '}
          {formatBytes(getMaxUploadSizeBytes())}).
        </CardDescription>
      </CardHeader>

      <CardContent className="space-y-4">
        <div
          role="button"
          tabIndex={0}
          aria-label="Upload files by clicking or dragging and dropping"
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              fileInputRef.current?.click()
            }
          }}
          onDragOver={(e) => {
            e.preventDefault()
            e.stopPropagation()
            setIsDragOver(true)
          }}
          onDragLeave={(e) => {
            e.preventDefault()
            e.stopPropagation()
            setIsDragOver(false)
          }}
          onDrop={handleDrop}
          className={cn(
            'flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 py-8 text-center transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
            isDragOver
              ? 'border-primary bg-primary/5'
              : 'border-border bg-muted/20 hover:bg-muted/40',
          )}
        >
          <FileUp className="mb-2 h-8 w-8 text-muted-foreground" aria-hidden="true" />
          <p className="text-sm font-medium text-foreground">
            Drag and drop files here, or click to browse
          </p>
          <p className="mt-1 text-xs text-muted-foreground">
            Files are validated by the backend before storage.
          </p>
          <input
            ref={fileInputRef}
            id={inputId}
            type="file"
            multiple
            accept={ACCEPT_FILE_TYPES}
            onChange={handleFileInputChange}
            className="sr-only"
          />
        </div>

        {successNotice ? (
          <div
            role="status"
            className="flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800"
          >
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
            <span>{successNotice}</span>
          </div>
        ) : null}

        {queue.length > 0 ? (
          <div className="space-y-3">
            <ul className="space-y-2" aria-label="Upload queue">
              {queue.map((item) => (
                <li
                  key={item.localId}
                  className="rounded-lg border bg-card p-3 text-sm"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <p className="truncate font-medium text-foreground">{item.file.name}</p>
                      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                        <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[11px] text-foreground">
                          {item.extension}
                        </span>
                        <span>{formatBytes(item.file.size)}</span>
                        <span className="capitalize">
                          {item.state === 'uploading'
                            ? `Uploading (${item.progress}%)`
                            : item.state === 'waiting'
                              ? 'Waiting to upload'
                              : item.state}
                        </span>
                      </div>
                    </div>

                    <div className="flex items-center gap-1">
                      {item.state === 'failed' ? (
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          onClick={() => void uploadSingleItem(item)}
                          disabled={isUploadingBatch}
                          aria-label={`Retry ${item.file.name}`}
                        >
                          <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Retry</span>
                        </Button>
                      ) : null}
                      {item.state !== 'uploading' ? (
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          onClick={() => removeQueueItem(item.localId)}
                          aria-label={`Remove ${item.file.name}`}
                        >
                          <Trash2 className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
                        </Button>
                      ) : null}
                    </div>
                  </div>

                  {item.state === 'uploading' ? (
                    <div
                      role="progressbar"
                      aria-valuenow={item.progress}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-label={`Upload progress for ${item.file.name}`}
                      className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-secondary"
                    >
                      <div
                        className="h-full bg-primary transition-all duration-150"
                        style={{ width: `${item.progress}%` }}
                      />
                    </div>
                  ) : null}

                  {item.errorMessage ? (
                    <p
                      role="alert"
                      className="mt-2 flex items-center gap-1.5 text-xs text-red-600"
                    >
                      <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span>{item.errorMessage}</span>
                    </p>
                  ) : null}
                </li>
              ))}
            </ul>

            <div className="flex flex-wrap items-center justify-end gap-2">
              {completedCount > 0 ? (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={isUploadingBatch}
                  onClick={() =>
                    setQueue((prev) => prev.filter((item) => item.state !== 'completed'))
                  }
                >
                  Clear completed
                </Button>
              ) : null}

              <Button
                type="button"
                size="sm"
                disabled={waitingCount === 0 || isUploadingBatch}
                onClick={() => void handleUploadAll()}
              >
                {isUploadingBatch
                  ? 'Uploading...'
                  : `Upload ${waitingCount} file${waitingCount === 1 ? '' : 's'}`}
              </Button>
            </div>
          </div>
        ) : null}
      </CardContent>
    </Card>
  )
}
