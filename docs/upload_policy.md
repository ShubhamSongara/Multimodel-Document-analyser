# Document Upload Policy (Phase 3 — Stage 1)

This document defines the supported-format policy and validation rules that Stage 3.2 (Backend Upload Implementation) and Stage 3.3 (Frontend Upload UI) must enforce.

## 1. Supported Formats

Only the following formats are permitted, defined centrally in `backend/app/core/supported_formats.py`:

| Format ID | Display Name | Allowed Extensions | Category |
|---|---|---|---|
| `pdf` | PDF | `.pdf` | `document` |
| `docx` | DOCX | `.docx` | `document` |
| `xlsx` | XLSX | `.xlsx` | `spreadsheet` |
| `csv` | CSV | `.csv` | `spreadsheet` |
| `txt` | TXT | `.txt` | `text` |
| `markdown` | Markdown | `.md`, `.markdown` | `text` |
| `png` | PNG | `.png` | `image` |
| `jpg` | JPG | `.jpg` | `image` |
| `jpeg` | JPEG | `.jpeg` | `image` |

## 2. Mandatory Upload Policy Rules

1. **Allowlist-only acceptance:** Only the formats listed in the centralized registry are supported. All other extensions and formats must be rejected by the backend.
2. **Extensions are not proof of file type:** A matching file extension alone must never be trusted as proof of actual file content.
3. **Actual file-type verification (Stage 3.2):** During backend upload implementation, uploaded files must undergo content/signature (magic-bytes) and MIME verification against the expected format before acceptance.
4. **Configurable maximum upload size:** Maximum upload file size must be configurable via centralized Pydantic Settings (`app/core/config.py`) and environment variables, not hardcoded inside route or service logic.
5. **Open configuration decision — Maximum File Size:** The project roadmap (`project.docx`) does **not** specify a numeric maximum upload size. No arbitrary limit has been invented in Stage 1; the exact maximum upload size (in bytes/MB) must be finalized before implementing upload-size enforcement in Stage 3.2.
