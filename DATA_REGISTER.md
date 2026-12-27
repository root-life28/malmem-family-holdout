# Data register

Every dataset used in this study, where it came from, and how to confirm that
you have the same file.

## CIC-MalMem-2022

| | |
|---|---|
| Publisher | Canadian Institute for Cybersecurity, University of New Brunswick |
| Home page | https://www.unb.ca/cic/datasets/malmem-2022.html |
| Reference | T. Carrier, P. Victor, A. Tekeoglu, A. H. Lashkari, "Detecting Obfuscated Malware using Memory Feature Engineering," ICISSP 2022 |
| What it is | Features extracted from Windows memory dumps with the Volatility framework (VolMemLyzer); one row per memory snapshot |
| File | `MalMem2022.csv` (published as `Obfuscated-MalMem2022.csv`), 19,635,558 bytes |
| SHA-256 | `cc7a637a174ffe797e0af0375bce3c09561f0dc8b8115c0a6292718034f5012a` |
| Retrieved | 2026-12-27, from the public mirror `huggingface.co/datasets/bvk/CIC-MalMem-2022` (the publisher's site serves the file through a registration form) |
| Checked against the publisher's description | 58,596 rows; 29,298 benign and 29,298 malware; 15 families in 3 categories. All match. |
| Personal data | None. Rows are counts and averages over operating-system objects in laboratory virtual machines. |
| Redistribution | Not redistributed in this repository. `scripts/download_data.py` fetches it and verifies the checksum; the loader refuses a file with a different checksum. |

### Columns

55 numeric features from nine Volatility plugins (`pslist`, `dlllist`,
`handles`, `ldrmodules`, `malfind`, `psxview`, `modules`, `svcscan`,
`callbacks`), plus `Class` (Benign / Malware), `Category` and `Filename`.
`Category` has the form `Ransomware-Conti-<hash>-<n>.raw`; this study splits it
into category and family.

### Preprocessing

Rows that are exact duplicates on the 55 features and the class label are
removed (569 rows), leaving 58,027: 29,231 benign and 28,796 malware.

### Families after de-duplication

| Category | Family | Samples |
|---|---|---|
| Ransomware | Ako | 2,000 |
| Ransomware | Conti | 1,987 |
| Ransomware | Maze | 1,754 |
| Ransomware | Pysa | 1,657 |
| Ransomware | Shade | 2,125 |
| Spyware | 180solutions | 1,999 |
| Spyware | CWS | 1,999 |
| Spyware | Gator | 1,990 |
| Spyware | TIBS | 1,406 |
| Spyware | Transponder | 2,403 |
| Trojan | Emotet | 1,967 |
| Trojan | Reconyc | 1,568 |
| Trojan | Refroso | 1,996 |
| Trojan | Scar | 1,999 |
| Trojan | Zeus | 1,946 |

### Known properties that affect conclusions

- Three features have a single value in every row: `pslist.nprocs64bit`,
  `handles.nport`, `svcscan.interactive_process_services`.
- Benign and malware snapshots differ in system-wide counts such as the number
  of Windows services (see VALIDATION_REPORT.md, "What the detector relies on").
- All snapshots come from the publisher's laboratory environment.
