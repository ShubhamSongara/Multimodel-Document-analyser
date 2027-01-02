export type AnswerStatus =
  | 'SUPPORTED'
  | 'PARTIALLY_SUPPORTED'
  | 'INSUFFICIENT_EVIDENCE'
  | 'CONFLICTING_EVIDENCE'
  | 'GENERATION_FAILED'

export interface CitationItem {
  citation_id: string
  evidence_id: string
  chunk_id: string
  document_id: string
  document_name: string
  source_file: string
  page_number: number | null
  sheet_name: string | null
  row_start: number | null
  row_end: number | null
  section_heading: string | null
  chunk_type: string
  supporting_quote: string
  is_excerpt: boolean
}

export interface ClaimVerificationItem {
  claim_id: string
  claim_text: string
  evidence_ids: string[]
  citation_ids: string[]
  verification_status: string
  explanation: string | null
}

export interface ChatItem {
  id: string
  workspace_id: string
  user_id: string
  title: string | null
  summary: string | null
  selected_document_ids: string[] | null
  created_at: string
  updated_at: string
}

export interface ChatListResponse {
  items: ChatItem[]
  total: number
  limit: number
  offset: number
}

export interface MessageItem {
  id: string
  chat_id: string
  role: 'user' | 'assistant' | 'system'
  content: string
  sequence: number | null
  answer_status: AnswerStatus | null
  citations: CitationItem[]
  claim_verification: ClaimVerificationItem[]
  document_ids: string[] | null
  warnings: string[]
  metadata: Record<string, unknown>
  created_at: string
}

export interface MessageListResponse {
  chat_id: string
  items: MessageItem[]
  total: number
  limit: number
  offset: number
}

export interface SendMessageResponse {
  chat: ChatItem
  user_message: MessageItem
  assistant_message: MessageItem
}

export interface SourceRowRef {
  document_id: string
  file_name: string
  sheet_name: string | null
  row_numbers: number[]
  total_matching_rows: number
  truncated: boolean
  note?: string | null
}

export interface CalculationExplanation {
  question: string
  document_id: string
  file_name: string
  sheet_name: string | null
  operation: string
  columns_used: string[]
  filters_applied: string[]
  grouping: string[]
  aggregations: string[]
  missing_value_handling: string
  records_considered: number
  records_excluded: number
  summary_text: string
}

export interface ChartSpecification {
  chart_type: 'bar' | 'line' | 'pie' | 'scatter'
  title: string
  x_axis_field: string
  x_axis_label: string
  y_axis_field: string
  y_axis_label: string
  series: Array<{ key: string; label: string }>
  labels: string[]
  data: Array<Record<string, unknown>>
  source_file: string
  sheet_name: string | null
  source_references?: SourceRowRef | null
}

export interface AnalyticsMetadata {
  route: string
  document_id: string
  file_name: string
  sheet_name: string | null
  columns: string[]
  rows: Array<Record<string, unknown>>
  total_output_rows: number
  truncated: boolean
  explanation: CalculationExplanation
  source_references: SourceRowRef
}

export interface DocumentSourcePreview {
  document_id: string
  document_name: string
  file_extension: string
  mime_type: string
  status: string
  chunk_id: string | null
  page_number: number | null
  sheet_name: string | null
  row_start: number | null
  row_end: number | null
  section_heading: string | null
  chunk_type: string | null
  content: string
  preview_kind: 'chunk_text' | 'metadata_only'
}
