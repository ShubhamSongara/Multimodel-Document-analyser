# Phase 5 — Stage 5.4: Chunking Evaluation Report

- **Evaluated at:** 2026-12-22T11:33:41.989421+00:00
- **Formats evaluated:** txt, markdown, pdf, docx, xlsx, csv, image

## Document Size Evaluation
| Label | Format | Size | Chunks | Avg Tokens | Empty | Oversized | Preserved |
|---|---|---|---:|---:|---:|---:|---|
| small_txt | txt | small | 1 | 19.0 | 0 | 0 | True |
| large_txt | txt | large | 3 | 261.0 | 0 | 0 | True |
| small_md | markdown | small | 1 | 11.0 | 0 | 0 | True |
| large_md | markdown | large | 3 | 167.0 | 0 | 0 | True |
| small_pdf | pdf | small | 1 | 11.0 | 0 | 0 | True |
| large_pdf | pdf | large | 4 | 17.8 | 0 | 0 | True |
| mixed_docx | docx | large | 2 | 30.0 | 0 | 0 | True |
| multi_sheet_xlsx | xlsx | large | 3 | 114.3 | 0 | 0 | True |
| large_csv | csv | large | 2 | 199.0 | 0 | 0 | True |
| image_png | image | small | 1 | 30.0 | 0 | 0 | True |
| image_jpg | image | small | 1 | 30.0 | 0 | 0 | True |
| image_jpeg | image | small | 1 | 30.0 | 0 | 0 | True |

## Overlap Evaluation
| Config | Overlap | Pairs | Shared Pairs | Avg Shared | Duplicates |
|---|---:|---:|---:|---:|---:|
| ov_0_doc_0 | 0 | 4 | 4 | 18.0 | 0 |
| ov_0_doc_1 | 0 | 2 | 0 | 0.0 | 0 |
| ov_1_doc_0 | 30 | 4 | 4 | 18.0 | 0 |
| ov_1_doc_1 | 30 | 2 | 0 | 0.0 | 0 |
| ov_2_doc_0 | 60 | 4 | 4 | 18.0 | 0 |
| ov_2_doc_1 | 60 | 2 | 0 | 0.0 | 0 |

## Chunk-Size Comparison
| Config | Target | Max | Overlap | Total | Avg | Median | Min | Max Obs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| target=150,max=220,ov=25 | 150 | 220 | 25 | 29 | 79.6 | 41.0 | 11 | 213 |
| target=350,max=500,ov=50 | 350 | 500 | 50 | 23 | 99.4 | 30.0 | 11 | 331 |
| target=600,max=800,ov=80 | 600 | 800 | 80 | 22 | 104.0 | 30.0 | 11 | 576 |

## Retrieval Usefulness (Lexical Baseline Only)
| Config | Top-K | Questions | Hit Rate | Mean Recall@K | Mean Precision@K | Source Acc |
|---|---:|---:|---:|---:|---:|---:|
| target=150,max=220,ov=25 | 3 | 7 | 1.00 | 1.00 | 0.48 | 1.00 |
| target=350,max=500,ov=50 | 3 | 7 | 1.00 | 1.00 | 0.43 | 1.00 |
| target=600,max=800,ov=80 | 3 | 7 | 1.00 | 1.00 | 0.43 | 1.00 |

## Quality & Validation Summary
- **Sentence integrity:** checked=23, suspicious=0, corrupted=0
- **Table readability:** checked=6, headers=True, aligned=True, row_ranges=True
- **Metadata validation:** checked=23, required=True, sequential=True, tokens=True, source_refs=True

## Passed Checks (4)
- All small and large documents preserved content with 0 empty chunks.
- Zero corrupted mid-word boundaries detected.
- All tabular chunks preserved headers, alignment, and row ranges.
- All 14 Stage 5.3 metadata fields validated across corpus.

## Failed Checks (0)
- None

## Recommendations
- Best lexical retrieval usefulness observed with 'target=150,max=220,ov=25' (hit_rate=1.00, mean_recall@3=1.00).
- Keep production defaults (target=350, max=500, overlap=50) unless Phase 6/7 embedding retrieval evaluation demonstrates gains from smaller or larger chunks.
