import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { AnalyticalChartCard } from '@/components/chat/AnalyticalChartCard'
import type { AnalyticsMetadata, ChartSpecification } from '@/types/chat'

describe('AnalyticalChartCard', () => {
  it('renders chart title, axis labels, data table, and calculation explanation', () => {
    const analytics: AnalyticsMetadata = {
      route: 'DATA_ANALYSIS_QUERY',
      document_id: 'doc-1',
      file_name: 'sales.xlsx',
      sheet_name: 'Quarterly Sales',
      columns: ['region', 'sum_revenue'],
      rows: [
        { region: 'East', sum_revenue: 75000 },
        { region: 'West', sum_revenue: 100000 },
      ],
      total_output_rows: 2,
      truncated: false,
      explanation: {
        question: 'Total revenue by region',
        document_id: 'doc-1',
        file_name: 'sales.xlsx',
        sheet_name: 'Quarterly Sales',
        operation: 'group_aggregate',
        columns_used: ['region', 'revenue'],
        filters_applied: [],
        grouping: ['region'],
        aggregations: ['sum(revenue)'],
        missing_value_handling: 'Missing values excluded.',
        records_considered: 3,
        records_excluded: 0,
        summary_text: 'Grouped sum.',
      },
      source_references: {
        document_id: 'doc-1',
        file_name: 'sales.xlsx',
        sheet_name: 'Quarterly Sales',
        row_numbers: [2, 3, 4],
        total_matching_rows: 3,
        truncated: false,
      },
    }

    const chartSpec: ChartSpecification = {
      chart_type: 'bar',
      title: 'Sum Revenue by Region',
      x_axis_field: 'region',
      x_axis_label: 'Region',
      y_axis_field: 'sum_revenue',
      y_axis_label: 'Sum Revenue',
      series: [{ key: 'sum_revenue', label: 'Sum Revenue' }],
      labels: ['East', 'West'],
      data: analytics.rows,
      source_file: 'sales.xlsx',
      sheet_name: 'Quarterly Sales',
    }

    render(<AnalyticalChartCard analytics={analytics} chartSpec={chartSpec} />)

    expect(screen.getByText('Sum Revenue by Region')).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'Sum Revenue by Region' })).toBeInTheDocument()
    expect(screen.getByText(/sales\.xlsx/)).toBeInTheDocument()
    expect(screen.getByText(/Quarterly Sales/)).toBeInTheDocument()
    expect(screen.getAllByText('East').length).toBeGreaterThanOrEqual(2)
    expect(screen.getByText('75000')).toBeInTheDocument()
    expect(screen.getByText(/Source rows:/)).toBeInTheDocument()
  })

  it('does not render invalid or empty chart specifications', () => {
    const invalidSpec: ChartSpecification = {
      chart_type: 'bar',
      title: 'Empty',
      x_axis_field: 'region',
      x_axis_label: 'Region',
      y_axis_field: 'revenue',
      y_axis_label: 'Revenue',
      series: [],
      labels: [],
      data: [],
      source_file: 'empty.csv',
      sheet_name: null,
    }

    const { container } = render(<AnalyticalChartCard chartSpec={invalidSpec} />)
    expect(container.firstChild).toBeNull()
  })
})
