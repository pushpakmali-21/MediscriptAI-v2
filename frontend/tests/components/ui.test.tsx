import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { ExtractedRow } from '@/components/ui/ExtractedRow'
import { ConfidenceBadge } from '@/components/ui/ConfidenceBadge'
import { DosageDots } from '@/components/ui/DosageDots'
import { MarkdownReportView } from '@/components/scanner/MarkdownReportView'
import { GlossaryCardList } from '@/components/scanner/GlossaryCardList'
import { ReportChatPanel } from '@/components/scanner/ReportChatPanel'

describe('UI Components', () => {
  it('DosageDots renders 4 slots', () => {
    render(<DosageDots pattern="1-0-1" showLabels={true} />)
    expect(screen.getByText('Morn')).toBeInTheDocument()
    expect(screen.getByText('Night')).toBeInTheDocument()
  })

  it('ConfidenceBadge renders high confidence style', () => {
    render(<ConfidenceBadge confidence={0.9} />)
    expect(screen.getByText('90%')).toBeInTheDocument()
    expect(screen.getByText('High confidence')).toBeInTheDocument()
  })

  it('ConfidenceBadge renders low confidence style', () => {
    render(<ConfidenceBadge confidence={0.5} />)
    expect(screen.getByText('50%')).toBeInTheDocument()
    expect(screen.getByText('Verify with prescription')).toBeInTheDocument()
  })

  it('ExtractedRow renders data correctly', () => {
    render(
      <ExtractedRow 
        medicineName="Amoxicillin" 
        dosage="500mg" 
        frequency="1-1-1" 
        duration="5 days"
        confidence={0.88}
        instructions="After food"
      />
    )
    expect(screen.getByText('Amoxicillin')).toBeInTheDocument()
    expect(screen.getByText('500mg')).toBeInTheDocument()
    expect(screen.getByText('After food')).toBeInTheDocument()
    expect(screen.getByText('High confidence')).toBeInTheDocument()
  })

  it('MarkdownReportView renders headings and bold medical findings', () => {
    render(
      <MarkdownReportView
        content={'### 1. Plain-English Summary\n- **Margins clear:** No cancer cells found at the edge.'}
      />
    )
    expect(screen.getByText('1. Plain-English Summary')).toBeInTheDocument()
    expect(screen.getByText('Margins clear:')).toBeInTheDocument()
  })

  it('GlossaryCardList renders detected medical terms and source citations', () => {
    render(
      <GlossaryCardList
        terms={[
          {
            term: 'Gleason Score',
            domain: 'oncology_pathology',
            plain_explanation: 'Grades how closely prostate cells look like normal tissue.',
            context_in_report: 'Gleason Score: 3 + 4 = 7',
            source_title: 'NCI Dictionary of Cancer Terms',
            relevance_score: 0.96,
          },
        ]}
      />
    )
    expect(screen.getByText('Gleason Score')).toBeInTheDocument()
    expect(screen.getByText('Pathology & Oncology')).toBeInTheDocument()
    expect(screen.getByText('NCI Dictionary of Cancer Terms')).toBeInTheDocument()
    expect(screen.getByTestId('source-chip')).toBeInTheDocument()
  })

  it('ReportChatPanel renders suggested prompts for pathology reports', () => {
    render(
      <ReportChatPanel
        reportText="Prostatic adenocarcinoma, Gleason 3+4=7"
        documentType="pathology_biopsy"
        messages={[]}
        onAppendMessage={() => {}}
      />
    )
    expect(screen.getByText('Ask About This Document (Local Gemma RAG)')).toBeInTheDocument()
    expect(screen.getByText('What do the margins or invasion lines mean?')).toBeInTheDocument()
  })
})
