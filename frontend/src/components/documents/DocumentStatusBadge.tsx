import { AlertTriangle, CheckCircle2, Clock, Loader2, UploadCloud } from 'lucide-react'

import { Badge, type BadgeProps } from '@/components/ui/badge'

interface StatusConfig {
  label: string
  variant: BadgeProps['variant']
  icon: typeof Clock
}

const STATUS_MAP: Record<string, StatusConfig> = {
  UPLOADED: {
    label: 'Uploaded',
    variant: 'secondary',
    icon: UploadCloud,
  },
  VALIDATING: {
    label: 'Validating',
    variant: 'secondary',
    icon: Loader2,
  },
  PENDING_PROCESSING: {
    label: 'Pending',
    variant: 'outline',
    icon: Clock,
  },
  PROCESSING: {
    label: 'Processing',
    variant: 'default',
    icon: Loader2,
  },
  RETRYING: {
    label: 'Retrying',
    variant: 'outline',
    icon: Loader2,
  },
  COMPLETED: {
    label: 'Completed',
    variant: 'success',
    icon: CheckCircle2,
  },
  FAILED: {
    label: 'Failed',
    variant: 'destructive',
    icon: AlertTriangle,
  },
}

interface DocumentStatusBadgeProps {
  status: string
  processingStatus?: string | null
}

export function DocumentStatusBadge({ status, processingStatus }: DocumentStatusBadgeProps) {
  const effective =
    processingStatus?.trim().toUpperCase() === 'RETRYING'
      ? 'RETRYING'
      : status?.trim().toUpperCase() || ''
  const config = STATUS_MAP[effective]

  if (!config) {
    return (
      <Badge variant="outline" className="gap-1">
        <Clock className="h-3 w-3" aria-hidden="true" />
        <span>{status?.trim() || 'Unknown'}</span>
      </Badge>
    )
  }

  const Icon = config.icon
  const isAnimated =
    effective === 'PROCESSING' || effective === 'VALIDATING' || effective === 'RETRYING'

  return (
    <Badge variant={config.variant} className="gap-1">
      <Icon
        className={`h-3 w-3 ${isAnimated ? 'animate-spin' : ''}`}
        aria-hidden="true"
      />
      <span>{config.label}</span>
    </Badge>
  )
}
