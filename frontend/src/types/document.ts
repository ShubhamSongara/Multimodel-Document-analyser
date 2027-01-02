/** Document processing statuses defined in `backend/app/core/document_status.py`. */
export type DocumentStatus =
  | 'UPLOADED'
  | 'VALIDATING'
  | 'PENDING_PROCESSING'
  | 'PROCESSING'
  | 'COMPLETED'
  | 'FAILED'

/** Document metadata record matching `backend/app/schemas/document.py` (`DocumentResponse`). */
export interface DocumentItem {
  id: string
  workspace_id: string
  user_id: string
  original_filename: string
  file_extension: string
  mime_type: string
  file_size_bytes: number
  checksum: string | null
  status: string
  processing_status?: string | null
  processing_stage?: string | null
  progress_percentage?: number | null
  processing_error?: string | null
  active_job_id?: string | null
  created_at: string
  updated_at: string
}

export interface ReprocessDocumentResponse {
  document_id: string
  job_id: string
  status: string
  processing_status: string
  current_stage: string
  message: string
}
