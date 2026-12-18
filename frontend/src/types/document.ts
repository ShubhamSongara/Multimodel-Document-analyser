/** Document processing statuses defined in `backend/app/models/document.py`. */
export type DocumentStatus =
  | 'UPLOADED'
  | 'VALIDATING'
  | 'PENDING_PROCESSING'
  | 'PROCESSING'
  | 'COMPLETED'
  | 'FAILED'

/** Document metadata record matching `backend/app/models/document.py`. */
export interface DocumentItem {
  id: string
  workspace_id: string
  user_id: string
  original_filename: string
  stored_filename: string | null
  file_extension: string
  mime_type: string
  file_size_bytes: number
  storage_path: string | null
  checksum: string | null
  status: string
  created_at: string
  updated_at: string
}
