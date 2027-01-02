import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { DocumentRow } from '@/components/documents/DocumentRow'
import type { DocumentItem } from '@/types/document'

const baseDoc: DocumentItem = {
  id: 'doc-1',
  workspace_id: 'ws-1',
  user_id: 'user-1',
  original_filename: 'Module2_Study_Notes.pdf',
  file_extension: 'pdf',
  mime_type: 'application/pdf',
  file_size_bytes: 102400,
  checksum: null,
  status: 'PENDING_PROCESSING',
  created_at: '2027-01-01T12:00:00Z',
  updated_at: '2027-01-01T12:00:00Z',
}

describe('Phase 12 DocumentRow status & actions', () => {
  it('displays Pending status for PENDING_PROCESSING', () => {
    render(<DocumentRow document={baseDoc} />)
    expect(screen.getByText('Pending')).toBeInTheDocument()
  })

  it('displays Processing stage and progress percentage', () => {
    render(
      <DocumentRow
        document={{
          ...baseDoc,
          status: 'PROCESSING',
          processing_status: 'RUNNING',
          processing_stage: 'EXTRACTING',
          progress_percentage: 25,
        }}
      />,
    )
    expect(screen.getByText('Processing')).toBeInTheDocument()
    expect(screen.getByText('extracting')).toBeInTheDocument()
    expect(screen.getByText('25%')).toBeInTheDocument()
  })

  it('displays Failed safe error message and Retry button', () => {
    const onReprocess = vi.fn()
    render(
      <DocumentRow
        document={{
          ...baseDoc,
          status: 'FAILED',
          processing_status: 'FAILED',
          processing_error: 'Temporary embedding rate limit exceeded.',
        }}
        onReprocess={onReprocess}
      />,
    )
    expect(screen.getByText('Failed')).toBeInTheDocument()
    expect(screen.getByText('Temporary embedding rate limit exceeded.')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /retry module2_study_notes\.pdf/i }))
    expect(onReprocess).toHaveBeenCalledTimes(1)
  })

  it('displays Completed status and Reprocess button', () => {
    const onReprocess = vi.fn()
    render(
      <DocumentRow
        document={{
          ...baseDoc,
          status: 'COMPLETED',
          processing_status: 'COMPLETED',
          progress_percentage: 100,
        }}
        onReprocess={onReprocess}
      />,
    )
    expect(screen.getByText('Completed')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /reprocess module2_study_notes\.pdf/i })).toBeInTheDocument()
  })
})
