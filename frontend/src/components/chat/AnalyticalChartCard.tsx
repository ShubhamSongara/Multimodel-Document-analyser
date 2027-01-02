import { BarChart3, FileSpreadsheet } from 'lucide-react'

import type { AnalyticsMetadata, ChartSpecification } from '@/types/chat'

interface AnalyticalChartCardProps {
  analytics?: AnalyticsMetadata | null
  chartSpec?: ChartSpecification | null
}

const PIE_COLORS = ['#2563eb', '#16a34a', '#d97706', '#dc2626', '#7c3aed', '#0891b2']

function isValidChartSpec(spec: ChartSpecification | null | undefined): spec is ChartSpecification {
  if (!spec) return false
  if (!spec.title || !spec.x_axis_field || !spec.y_axis_field) return false
  if (!Array.isArray(spec.data) || spec.data.length === 0) return false
  return spec.data.some((row) => typeof row[spec.y_axis_field] === 'number')
}

function renderSvgChart(spec: ChartSpecification) {
  const width = 480
  const height = 220
  const padLeft = 48
  const padRight = 20
  const padTop = 20
  const padBottom = 42
  const innerW = width - padLeft - padRight
  const innerH = height - padTop - padBottom

  const values = spec.data.map((row) => Number(row[spec.y_axis_field] ?? 0))
  const maxVal = Math.max(...values, 1)
  const minVal = Math.min(...values, 0)
  const range = Math.max(maxVal - minVal, 1)

  if (spec.chart_type === 'pie') {
    const total = values.reduce((acc, v) => acc + Math.max(v, 0), 0)
    if (total <= 0) return null
    const cx = 110
    const cy = 110
    const r = 80
    let startAngle = 0

    return (
      <div className="flex flex-wrap items-center gap-4">
        <svg
          viewBox="0 0 220 220"
          className="h-44 w-44 shrink-0"
          role="img"
          aria-label={spec.title}
        >
          {spec.data.map((row, idx) => {
            const val = Math.max(Number(row[spec.y_axis_field] ?? 0), 0)
            const sliceAngle = (val / total) * Math.PI * 2
            const endAngle = startAngle + sliceAngle
            const x1 = cx + r * Math.cos(startAngle)
            const y1 = cy + r * Math.sin(startAngle)
            const x2 = cx + r * Math.cos(endAngle)
            const y2 = cy + r * Math.sin(endAngle)
            const largeArc = sliceAngle > Math.PI ? 1 : 0
            const d = `M ${cx} ${cy} L ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2} Z`
            startAngle = endAngle
            return (
              <path
                key={idx}
                d={d}
                fill={PIE_COLORS[idx % PIE_COLORS.length]}
                stroke="#ffffff"
                strokeWidth="1.5"
              />
            )
          })}
        </svg>
        <div className="space-y-1 text-xs">
          {spec.data.map((row, idx) => (
            <div key={idx} className="flex items-center gap-2">
              <span
                className="inline-block h-2.5 w-2.5 rounded-xs"
                style={{ backgroundColor: PIE_COLORS[idx % PIE_COLORS.length] }}
              />
              <span className="font-medium">{String(row[spec.x_axis_field] ?? '')}:</span>
              <span className="text-muted-foreground">{String(row[spec.y_axis_field] ?? '')}</span>
            </div>
          ))}
        </div>
      </div>
    )
  }

  const count = spec.data.length
  const stepX = count > 1 ? innerW / (count - 1) : innerW / 2

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="h-52 w-full"
      role="img"
      aria-label={spec.title}
    >
      <line
        x1={padLeft}
        y1={padTop}
        x2={padLeft}
        y2={padTop + innerH}
        stroke="currentColor"
        strokeOpacity="0.25"
      />
      <line
        x1={padLeft}
        y1={padTop + innerH}
        x2={padLeft + innerW}
        y2={padTop + innerH}
        stroke="currentColor"
        strokeOpacity="0.25"
      />
      {spec.chart_type === 'bar'
        ? spec.data.map((row, idx) => {
            const val = Number(row[spec.y_axis_field] ?? 0)
            const barW = Math.max(12, Math.min(44, innerW / Math.max(count * 1.5, 1)))
            const x = padLeft + (idx + 0.5) * (innerW / count) - barW / 2
            const barH = Math.max(2, ((val - minVal) / range) * innerH)
            const y = padTop + innerH - barH
            return (
              <g key={idx}>
                <rect
                  x={x}
                  y={y}
                  width={barW}
                  height={barH}
                  rx="2"
                  fill={PIE_COLORS[0]}
                />
                <text
                  x={x + barW / 2}
                  y={padTop + innerH + 14}
                  textAnchor="middle"
                  className="fill-muted-foreground text-[9px]"
                >
                  {String(row[spec.x_axis_field] ?? '').slice(0, 10)}
                </text>
              </g>
            )
          })
        : null}

      {spec.chart_type === 'line' ? (
        <>
          <polyline
            fill="none"
            stroke={PIE_COLORS[0]}
            strokeWidth="2"
            points={spec.data
              .map((row, idx) => {
                const val = Number(row[spec.y_axis_field] ?? 0)
                const x = count === 1 ? padLeft + innerW / 2 : padLeft + idx * stepX
                const y = padTop + innerH - ((val - minVal) / range) * innerH
                return `${x},${y}`
              })
              .join(' ')}
          />
          {spec.data.map((row, idx) => {
            const val = Number(row[spec.y_axis_field] ?? 0)
            const x = count === 1 ? padLeft + innerW / 2 : padLeft + idx * stepX
            const y = padTop + innerH - ((val - minVal) / range) * innerH
            return <circle key={idx} cx={x} cy={y} r="3.5" fill={PIE_COLORS[0]} />
          })}
        </>
      ) : null}

      {spec.chart_type === 'scatter'
        ? spec.data.map((row, idx) => {
            const val = Number(row[spec.y_axis_field] ?? 0)
            const x = count === 1 ? padLeft + innerW / 2 : padLeft + idx * stepX
            const y = padTop + innerH - ((val - minVal) / range) * innerH
            return <circle key={idx} cx={x} cy={y} r="4.5" fill={PIE_COLORS[2]} />
          })
        : null}
    </svg>
  )
}

export function AnalyticalChartCard({ analytics, chartSpec }: AnalyticalChartCardProps) {
  const validChart = isValidChartSpec(chartSpec)
  if (!analytics && !validChart) {
    return null
  }

  const columns = analytics?.columns ?? (validChart ? Object.keys(chartSpec.data[0]) : [])
  const rows = analytics?.rows ?? (validChart ? chartSpec.data : [])
  const fileName = analytics?.file_name ?? chartSpec?.source_file ?? ''
  const sheetName = analytics?.sheet_name ?? chartSpec?.sheet_name ?? null
  const explanation = analytics?.explanation
  const sourceRefs = analytics?.source_references ?? chartSpec?.source_references

  return (
    <div className="space-y-3 rounded-md border bg-muted/20 p-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-semibold text-foreground">
          {validChart ? (
            <BarChart3 className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
          ) : (
            <FileSpreadsheet className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
          )}
          <span>{validChart ? chartSpec.title : 'Structured Calculation Breakdown'}</span>
        </div>
        {fileName ? (
          <span className="text-[11px] text-muted-foreground">
            {fileName}
            {sheetName ? ` · Sheet: ${sheetName}` : ''}
          </span>
        ) : null}
      </div>

      {validChart ? (
        <div className="space-y-1 rounded border bg-background p-2.5">
          <div className="flex items-center justify-between text-[11px] text-muted-foreground">
            <span>Y: {chartSpec.y_axis_label}</span>
            <span>X: {chartSpec.x_axis_label}</span>
          </div>
          {renderSvgChart(chartSpec)}
        </div>
      ) : null}

      {rows.length > 0 && columns.length > 0 ? (
        <div className="overflow-x-auto rounded border bg-background">
          <table className="w-full border-collapse text-left text-[11px]">
            <thead>
              <tr className="border-b bg-muted/40">
                {columns.map((col) => (
                  <th key={col} className="px-2 py-1.5 font-medium text-foreground">
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, 15).map((row, idx) => (
                <tr key={idx} className="border-b last:border-b-0">
                  {columns.map((col) => (
                    <td key={col} className="px-2 py-1 text-muted-foreground">
                      {row[col] === null || row[col] === undefined ? '—' : String(row[col])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      {explanation ? (
        <div className="space-y-0.5 text-[11px] text-muted-foreground">
          <div>
            <span className="font-medium text-foreground">Operation:</span> {explanation.operation} ·{' '}
            <span className="font-medium text-foreground">Considered:</span>{' '}
            {explanation.records_considered} ·{' '}
            <span className="font-medium text-foreground">Excluded:</span>{' '}
            {explanation.records_excluded}
          </div>
          <div>{explanation.missing_value_handling}</div>
          {sourceRefs && sourceRefs.row_numbers.length > 0 ? (
            <div>
              <span className="font-medium text-foreground">Source rows:</span>{' '}
              {sourceRefs.row_numbers.slice(0, 12).join(', ')}
              {sourceRefs.total_matching_rows > 12
                ? ` (+${sourceRefs.total_matching_rows - 12} more)`
                : ''}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
