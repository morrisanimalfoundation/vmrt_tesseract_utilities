# Veterinary Medical Record Transcriber (VMRT) Tesseract Utilities

The Golden Retriever Lifetime Study (GRLS) has thousands of electronic medical records (EMRs) that contain
valuable information. The VMRT project automates data extraction from these EMRs. This repository contains
Tesseract-based scripts to help evaluate the dataset. The unstructured text extracted from the EMRs may or
may not be valuable, but understanding the quantity of low-confidence records is very useful.

Goals:

- Build a dataset to understand the composition of EMRs
- Homogenize the format of PDF and text files (more to come)
- Determine confidence scores for optical character recognition from PDFs
- Automatically scrub personally (or dog) identifiable information (PII)
- Perform plain text substitution on the corpus
- Extract metadata, such as subject id, study year, related visit

## Contents

- [How it works](#how-it-works)
- [What you need before you start](#what-you-need-before-you-start)
- [Quick start](#quick-start)
- [Running the pipeline](#running-the-pipeline)
- [Where the results go](#where-the-results-go)
- [Stopping, restarting, and starting over](#stopping-restarting-and-starting-over)
- [Redoing records after the text layer change](#redoing-records-after-the-text-layer-change)
- [Reference data files](#reference-data-files)
- [Troubleshooting](#troubleshooting)
- [Working with git](#working-with-git)
- [Development](#development)
- [License](#license)

## How it works

The pipeline is five scripts that you run one after another. Each one picks up where the previous one left
off:

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `create_transcription_process.py` | Finds the EMR files and queues them for processing |
| 2 | `transcribe_pdfs.py` | Turns each PDF into text: copies the text out of pages made on a computer, and runs OCR (Tesseract) on the rest |
| 3 | `replace_strings.py` | Replaces known identifying values (e.g. subject IDs) with a placeholder |
| 4 | `pii_scrubber.py` | Finds and removes remaining PII using an NLP model (Presidio) |
| 5 | `visit_date_miner.py` | Matches dates found in the text to known vet visit dates |

Progress is tracked in a MySQL database: each source file gets a row in `transcription_input`, and each
step records its result (OCR text, scrubbed text, mined metadata) in `transcription_output` and
`transcription_metadata`. The scripts use those tables to work out which files still need processing.

Everything runs inside Docker containers, so you do not need to install Python, Tesseract, or MySQL on your
own computer.

## What you need before you start

- **A terminal.** macOS and Linux work out of the box. On Windows, install
  [WSL2](https://learn.microsoft.com/windows/wsl/install) and run every command in this README from the WSL
  terminal — `run.sh` is a Bash script and will not run in PowerShell or Command Prompt.
- **Git** — [installation instructions](https://git-scm.com/downloads). Check with `git --version`.
- **Docker Desktop** (or Docker Engine with the Compose plugin) —
  [installation instructions](https://docs.docker.com/get-started/get-docker/). Docker must be **running**
  before you start. Check with `docker compose version`.
- **The raw GRLS EMR PDFs** available as a folder on your computer (a synced Dropbox folder, a mounted
  network share, etc.).
- **The two GRLS reference files**, `dog_profile.tsv` and `vet_visits.tsv` (see
  [Reference data files](#reference-data-files)). These are **not** included in this repository — ask your
  research lead for them.
- Several gigabytes of free disk space and a good internet connection for the first build.

## Quick start

### 1. Download the code

```bash
git clone https://github.com/morrisanimalfoundation/vmrt_tesseract_utilities.git
cd vmrt_tesseract_utilities
```

This creates a `vmrt_tesseract_utilities` folder in whatever folder your terminal is currently in. Every
command in the rest of this section is run from inside that folder.

### 2. Create your `.env` file

The `.env` file holds the database password. Make your own copy of the example:

```bash
cp example.env .env
```

The example values work as they are, so you can leave the file alone. If you do want a different password,
open `.env` in a text editor and change it in **both** lines — it appears once in `SQL_PASSWORD` and once
inside `SQL_CONNECTION_STRING`, and the two must match. Use only letters and numbers.

### 3. Put the reference files in place

Create a `data` folder and copy the two reference files into it:

```bash
mkdir -p data
```

```
vmrt_tesseract_utilities/
└── data/
    ├── dog_profile.tsv
    └── vet_visits.tsv
```

### 4. Tell Docker where your EMR PDFs are

Open `docker-compose.yml` in a text editor and find the last line:

```yaml
      device: "$HOME/MAF\ Dropbox/GRLS/Operations/ENROLLED\ DOGS"
```

Change the path to the folder on **your** computer that holds the EMR PDFs. Two things to know:

- `$HOME` means your home folder (e.g. `/Users/yourname` on macOS), so `$HOME/Documents/emrs` is the `emrs`
  folder inside your Documents.
- Inside this file, every space in a folder name must be written as `\ ` (backslash, then space), as in
  the example above.

The folder must already exist. The scripts look for the dog's subject ID (`094-` followed by six digits,
e.g. `094-000520`) somewhere in each file's folder path; files that are not under a folder named with a
subject ID are skipped. The ID can't touch other digits: a folder named `094-0001312` or `1094-000131` is
skipped, with a warning in the log, rather than being filed under dog `094-000131`.

> This edit is specific to your computer. **Do not commit it** — see [Working with git](#working-with-git).

### 5. Start the environment

```bash
./run.sh
```

The first run downloads the prebuilt workspace image (about 1 GB) and the MySQL image, which takes a few
minutes depending on your connection. Later runs only download what has changed. When it finishes you will see
a new prompt that looks something like this:

```
vmrt@3f2a9c1d7e4b:/workspace$
```

You are now **inside the container**. `/workspace` is this repository, and `/data` is the EMR folder you
chose in step 4. The database tables have already been created for you.

Check that your EMRs are visible:

```bash
ls /data
```

If that shows your EMR folders, you are ready to run the pipeline.

## Running the pipeline

Run these five commands in order, inside the container, from `/workspace`. Wait for each one to finish
before starting the next. The copy-paste versions below use the default settings.

**1. Register files for processing** — walks `/data`, reads each dog's subject ID from the folder path, and
queues the PDFs (other files in the folders, such as image viewer exports, are skipped). Running it again only
adds PDFs that aren't registered yet, so rerun it after new records arrive.

```bash
python scripts/create_transcription_process.py /data
```

**2. Get the text** — turns each queued PDF into text. Most pages were made on a computer (printed to PDF by
the clinic's software), so the PDF already holds their exact text: those pages are copied out with `pdftotext
-layout`, which makes no reading mistakes and keeps each table row on one line. Every other page is read with
Tesseract OCR, which is the slow part:

- scans, including scans that came with the scanner's or fax's own OCR text (it's read again, since its quality
  is unknown);
- pages with too little text to be the page's own (under 100 characters, such as a fax header on a scan);
- pages with an image covering 10% or more of them, such as a scanned lab report pasted into a letter, since the
  PDF's text doesn't include the image's;
- pages whose text is garbled, which a broken font can do: they look right, but copy out as symbols.

On the real records that's about 73% of pages copied out and 27% read with OCR; issue #82 has how each rule was
checked. Text copied out of the PDF has no OCR confidence score, so its `ocr_confidence` is left empty, and every
result records where its text came from (see [Where the results go](#where-the-results-go)). To read every page
with OCR instead, as before, add `--ocr-only`.

A page read with OCR that reads poorly is checked for being scanned sideways or upside down, and if it was, it's
turned upright and read again. Before November 2026, pages upside down or turned 90 degrees counter-clockwise came
out as garbage, and every later step worked from that text. To redo records processed before then, start over from
step 1 with an empty database (see [Stopping, restarting, and starting over](#stopping-restarting-and-starting-over)).
Records processed before step 2 started copying text out of PDFs can be redone without starting over; see
[Redoing records after the text layer change](#redoing-records-after-the-text-layer-change). Otherwise steps 2 to 5
skip the files they have already processed, so running them again changes nothing.

```bash
python scripts/transcribe_pdfs.py /workspace/output
```

**3. Replace known identifying strings** — replaces every value in one column of a TSV/CSV file with a
placeholder. This example replaces each dog's subject ID with `<ID>`:

```bash
python scripts/replace_strings.py data/dog_profile.tsv subject_id "<ID>" /workspace/output
```

The four arguments are, in order: the data file, the column to read values from, the replacement text, and
the output folder. You can run this step several times with different files or columns (for example, a list
of dog names); each run builds on the previous one.

The script records which files have completed each replacement pass. Re-running the same command skips completed files and selects the next batch; repeat it until no files remain, or pass `--until-done` to process every batch in one run. A different ordered target list or replacement string starts a new pass. Complete all replacement passes before step 4; a later pass does not automatically rerun PII scrubbing for files already scrubbed.

A file that fails (for example, its OCR text file is missing) is recorded as failed for that pass, the run carries on, and the summary at the end lists it. Failed files are skipped on later runs of the pass; add `--retry-failed` to try them again. Each file is written to a temporary file, saved to disk and then swapped into place, so a crash, a power cut or a full disk leaves either the old text or the new text, never a mix. A hard kill part way through a write can leave a hidden `.tmp` file next to the outputs; it's harmless and can be deleted.

Once no files are left to process, the script also checks that every file already completed for the pass still has its output file. Missing ones are listed at the end and in `output/missing_replacement_outputs_pass_<pass id>.txt`, with their `transcription_output` ids; the report is removed once nothing is missing. A file's text is the result of every pass run on it, so a missing one can only be rebuilt from its OCR text: for each listed file, set `list_replacement_output_file` back to `NULL` in `transcription_output`, delete that output's rows in `string_replacement_completion`, then rerun every replacement pass in order.

The script exits with code 0 when everything succeeded, 3 when it finished but some files failed or are missing, and 1 if it couldn't run at all. A scheduler such as Jenkins can tell 3 apart from a crash, but **don't start step 4 until every replacement pass exits with 0**: a failed file still contains the strings the pass should have replaced, and step 4 would scrub and save it anyway, with no later chance to remove them.

**4. Scrub PII** — uses an NLP model to find and remove names, addresses, phone numbers, and similar. The
model is built into the image at a pinned version, so no internet connection is needed (see **Updating the PII
scrubber's model** below).

What it keeps and removes, beyond what the model finds on its own:

- **Dates and times are kept.** They're still listed in the confidence report (marked `"Scrubbed": false`),
  which is where step 5 reads them from. Step 5 only reads the report's dates that weren't scrubbed, so a house
  number such as `2015 Oak St` isn't taken for one, even if the model read it as a date. Something found
  inside a date is kept with it only if it's just the date's words and numbers (`June` read as a name in
  `June 3, 2023`, or `03-14-23` read as a phone number); a real phone number, ID or name inside a date is still
  scrubbed, and so is a name inside a "date" with no number in it (`Owner: June`). A date that's only a month
  name that is also a first name (`April`, `May`, `June`, `August`, `Jan`) is scrubbed too, since it may be a
  person (`Spoke with April`), and on its own it's no use to step 5. A house number or ZIP code the model read as
  a date is scrubbed with the address around it (`<2015 N Cedar Ridge>`).
- **Addresses are removed whole.** US street addresses, PO boxes and "City, ST 12345" lines are replaced with
  one `<ADDRESS>`, along with anything else the model found overlapping them, so no street, state or ZIP code
  is left behind. Those other detections are still listed in the confidence report, marked
  `"Merged into": "ADDRESS"`. Without a ZIP code, only a state's full name counts (`Bend, Oregon`), since abbreviations
  after a comma are often medical ones (`Rabies, SC`), and `ID` only counts as Idaho after a city and a comma
  (`Boise, ID 83702`), so `Patient ID 12345` is kept. Street types count anywhere (`Street`, `Lane`, `Ave`,
  `Rd`, `Blvd`), except the abbreviations that are also medical ones (`St`, `Ln`, `Dr`, `Ct`, `Sq`, `Pl`), which
  only count when the address clearly goes on after them (a direction, suite, phone number, or a city, state
  and ZIP on the same line), or at the end of a line or before a comma when written in the same case as the street's name and
  after a house number of two or more digits (`22 Willow Ct`, `22 WILLOW CT`). A number followed by a unit
  (`1 ML`, `2 Cm`, `1 Yr`, `1 Tab`) is never a house number, and times and what a CT scan is of are never a
  street's name, so `4 Weeks Dr Smith`, `Dr N. Patel`, `1 Abdominal CT scan`, `Performed 1 Abdominal CT`,
  `CT W/CONTRAST`, `DAPP 1 ML SQ`, `1 Enlarged Popliteal LN` and `2 Mm ST Elevation` are kept. When the model
  finds only part of an address, such as a street's or city's
  name, the address parts right next to it on the same line are scrubbed with it: a house number and direction
  before it, and the rest of the street, a suite or unit and a ZIP code after it (`1234 N <Cedar Ridge> STE 100`,
  `<Springfield> 97477`). After a street, that includes a suite after a building's name of up to three words
  (`500 Main St Medical Center Ste 100A`), even when the model found only the street's name, but not after a city
  alone (`Portland Oncology Unit 4` keeps `Oncology Unit 4`). A state left on its own after a city is kept, since it
  doesn't identify anyone.
- **URLs need a scheme (`https://`), `www.`, or a common top-level domain** (`.com`, `.net`, `.org`, `.edu`,
  `.gov`, `.info` or `.biz`; the list is `BARE_DOMAIN_TLDS` in `vmrt_tesseract_utilities/pii_patterns.py`), so
  words OCR joined with a full stop, such as `lethargic.do`, are kept. Top-level domains that are also words in
  a vet record (`.dog`, `.vet`, `.pet`, `.care`, `.us` and others in `WORD_TLDS`) only count with a path after
  them (`cedarridge.vet/contact`), so `VOMITING.DOG` and `HOME.CARE` are kept. In a `www.` URL, a comma typed for
  a dot counts too, right after `www` or before a known top-level domain (`www.name,vet`); anywhere else a comma
  ends the URL, so the date in `www.name.com,11/05/2024` is kept.
- **Initials are kept, names are removed.** A name that's only initials (`JO`, `J.O.`), such as a staff
  column's, is left in and listed in the report as not scrubbed. Three capitals in a row (`TOM`) and anything
  after a title (`MRS. COX`) count as names. One caveat: a two-letter name written in capitals (`AL`) looks
  the same as initials.

```bash
python scripts/scrubbers/pii_scrubber.py /workspace/output
```

**5. Mine metadata** — compares dates found in the text with each dog's known visit dates to work out which
visit a document belongs to.

You can run this before step 4: a file without a PII scrubber report is searched using its text instead (the
output of step 3 if it ran, otherwise the raw OCR text), and the log says so. Raw text is noisier, so a date can
be matched that the scrubber's report wouldn't have produced, and once a file has a visit date it isn't searched
again. For the most reliable dates, finish step 4 first.

```bash
python scripts/metadata_miners/visit_date_miner.py /workspace/output \
  --visit-date-tsv=data/vet_visits.tsv \
  --dog-profile-tsv=data/dog_profile.tsv
```

### Options

Add `--help` to any script to see everything it accepts, e.g. `python scripts/transcribe_pdfs.py --help`.

All flags use hyphens (e.g. `--chunk-size`). The older underscore spellings (`--chunk_size`) are still accepted
for backwards compatibility, so existing scripts and commands keep working. Use the hyphen form in new code:

| Script | Document type | Batch size | Skip records | Show SQL | Other |
| --- | --- | --- | --- | --- | --- |
| `create_transcription_process.py` | `--document-type` | — | — | `--debug-sql` | |
| `transcribe_pdfs.py` | `--document-type` | `--chunk-size` | `--offset` | `--debug-sql` | `--retry-failed`, `--shard`, `--max-failure-rate`, `--ocr-only` |
| `replace_strings.py` | `--document-type` | `--chunk-size` | — | `--debug-sql` | `--max-workers`, `--no-multiprocessing`, `--until-done`, `--retry-failed` |
| `pii_scrubber.py` | `--document-type` | `--chunk-size` | `--offset` | `--debug-sql` | `--threshold`, `--config`, `--until-done`, `--retry-failed`, `--max-failure-rate` |
| `visit_date_miner.py` | — | `--chunk-size` | `--offset` | `--debug-sql` | `--visit-date-threshold`, `--search-unstructured-text-dir` |
| `redo_text_layer.py` | `--document-type` | `--chunk-size` | — | `--debug-sql` | `--dry-run`, `--workers`, `--keep-unreadable` (see [Redoing records after the text layer change](#redoing-records-after-the-text-layer-change)) |

- **Document type** (`document`, `page`, or `block`; default `document`) controls how finely the OCR output
  is split: one text file per PDF, one per page, or one per detected line of text. Whatever you choose in
  step 1 must be passed to steps 2, 3, and 4 as well, or those steps will find nothing to do.
- **Batch size** defaults to 1000 files per run in steps 2, 3, and 4. If you have more than 1000 files,
  re-run steps 2 and 4 until they stop finding files (step 2 prints `Found 0 files to transcribe`, step 4
  `Found 0 files to scrub`), or pass `--until-done` to step 4 to scrub every batch in one run. Step 3 skips files already completed for that replacement pass, so rerun the same command to process the next batch; no `--offset` is needed.
- Step 2 records each PDF it finishes as `success` or `failed` (`ocr_status` and `ocr_error` in
  `transcription_input`; `NULL` means not tried yet), keeps going after a failure, and lists every failed file at the end. Failed files are
  skipped on later runs; pass `--retry-failed` to try them again. If poppler or Tesseract isn't usable, step 2
  stops before touching any file and exits with 1.
- Steps 2 and 4 exit with 0 when a few files failed, with 3 when every file they tried failed (or more than
  `--max-failure-rate` of them, see below), and with 1 if they couldn't run at all. A run with no files to
  process exits with 0. Every file failing usually has one cause, such as a broken model, a bad config or a full
  disk, so a scheduler such as Jenkins checking the exit code sees that run as failed instead of successful.
- Exit code 3 doesn't mean quite the same in every step. Step 3 (`replace_strings.py`) exits with 3 when **any**
  file failed or is missing, since step 4 must not run on it. Steps 2 and 4 only exit with 3 when every file
  failed or more than `--max-failure-rate` did, since a few failures there leave nothing unsafe behind.
- `--max-failure-rate` (steps 2 and 4) is the largest share of the files tried, from 0 to 1, that can fail with
  the run still exiting with 0. The default `1` means only a run where every file failed exits with 3; for
  example, `--max-failure-rate 0.1` also exits with 3 when more than 1 file in 10 failed. The share is of the
  files that one run tried. Step 4 with `--until-done` tries every file, but step 2 has no `--until-done`, so its
  rate is of one `--chunk-size` batch: with 2,001 PDFs, a last run of 1 PDF that fails exits with 3, even though
  1 in 2,001 failed overall. Files marked failed for being cut short twice (`OcrInterrupted`,
  `ScrubInterrupted`) aren't read again, so they aren't counted: they're still listed as failed.
- Step 2 marks each PDF `started` while reading it. If the run is killed part way through a PDF (it ran out of
  memory, or the job was stopped), the next run finds it still `started` and tries it once more as `retrying`. If
  that attempt is cut short too, the PDF is marked `failed` with an `OcrInterrupted` error and skipped from then
  on, so one PDF that always runs out of memory can't stop every later run. `--retry-failed` tries it again. A
  PDF left `started` or `retrying` still counts as waiting to be transcribed.
- Step 2 renders pages at 200 dpi. A page too large for that is rendered at the highest resolution that keeps it
  under Pillow's image size limit (179M pixels) and Tesseract's limit of 32,767 pixels on a side, and the log says
  which resolution it used. This is usually a scan whose page size was set to several feet across, or a long, thin
  page such as a receipt. A page that would need less than 50 dpi fails with
  `PageTooLargeError` instead, since its text would be too small to read. A page at the limit takes about 4 GB of
  memory during OCR, so allow for that when choosing how many `--shard` runs to start at once.
- `--shard i/N` (step 2) runs OCR in parallel. Each run uses about one CPU core, so start N runs at once with
  `--shard 0/N`, `--shard 1/N`, ... `--shard N-1/N`: each takes only the PDFs whose database ID leaves remainder
  `i` when divided by N, so no two runs pick the same file. Don't use `--offset` for this: it counts from the
  files still waiting, which shrinks as the other runs finish files, so parallel runs skip some files and repeat
  others. Rerun each shard until it prints `Found 0 files to transcribe`.
  - **Every run going at the same time must use the same N.** Nothing in the database marks a file as taken, so
    runs with different N overlap (`0/2` and `0/3` both take ID 6) and OCR the same files twice, giving them
    extra output rows. A run can also find a PDF another run is reading still `started`, take it for one a killed
    run left behind, and in the end mark it failed with `OcrInterrupted`. To change N, stop every run first; files they finished are skipped from then on, as are
    files that failed (add `--retry-failed` to try those again).
  - The split is even when database IDs go up by 1, which is MySQL's default. On a server set up to step IDs by
    more (`auto_increment_increment`), some shards get no files.
- `--threshold` (step 4) is the minimum confidence score, from 0 to 1, a detection needs before it is
  removed. The default `0.0` removes everything the model flags. Raising it lets identifiers through: some,
  such as ZIP codes and house numbers, score around 0.4. GRLS subject IDs written as `094-012345` (or with a
  space, an en dash or nothing for the dash, a letter O for the first zero, an extra zero after the dash, or
  split across a line break or one blank line) are also matched by pattern with a score of 0.9, so those are
  removed at any threshold up to that. A split ID's `<ID>` keeps its line breaks, so the lines around it stay
  apart.
- Step 4 records each file it tries as `success` or `failed` (`pii_scrubber_status` and `pii_scrubber_error` in
  `transcription_output`; `NULL` means not tried yet), saving each file as it finishes. A file that fails is
  left unscrubbed, with no scrubbed output, and the run keeps going and lists every failed file at the end.
  Failed files are skipped on later runs; pass `--retry-failed` to try them again (each at most once per run).
  As with step 2, the run exits with 0 when only a few files failed, so check the list or the database; it
  exits with 3 when every file failed, or more than `--max-failure-rate` of them.
- Like step 2, step 4 marks each file `started` while scrubbing it. If the run is killed part way through a file,
  the next run tries it once more as `retrying`, and if that attempt is cut short too, marks it `failed` with a
  `ScrubInterrupted` error and skips it from then on. `--retry-failed` tries it again.
  - **Only one step 4 run (`pii_scrubber.py` or `scrub_txt_files.sh`) may use a database at a time.** Nothing in
    the database marks a file as taken, and a run can't tell a file another run is scrubbing from one a killed run
    left `started`. So a second run started meanwhile scrubs the same file again as `retrying`, using the same
    memory again (about 1.3 GB for a 1.2 million character text), and a third marks it `failed` with
    `ScrubInterrupted` while the others are still scrubbing it. The Jenkins job doesn't run two builds at once, so
    this only happens if you start a run by hand while a build, or another run, is going.
- Step 4 analyzes long texts in pieces of up to 100,000 characters, each ending at a line break where possible,
  since the NLP model refuses texts over 1,000,000 characters and needs about 1 GB of memory per 100,000 at
  once. A whole study's records OCR'd as one `document` can be over a million characters; a 1.2 million
  character text takes about 3 minutes and 1.3 GB. A piece never ends inside a subject ID. A name or address
  that runs across a piece's boundary could be missed, which only happens on a line of text longer than the
  piece.
- Step 4 skips files it has already scrubbed. After changing `--threshold` or updating the scrubber, files
  scrubbed before the change keep their old output: to scrub them again, set `pii_scrubber_output_file` and
  `pii_scrubber_confidence_file` back to `NULL` for those rows in `transcription_output` and rerun step 4. In
  particular, `scrub_txt_files.sh` used `--threshold=0.45` until November 2026, which left subject IDs, ZIP codes
  and house numbers in the text, so rescrub anything it processed before then. Output scrubbed before the
  address, URL, date and initials changes above (also November 2026) can have partial clinic addresses, so
  rescrub that too.
- `--visit-date-threshold` (step 5) is how many days apart a date in the text and a known visit date can be
  and still count as a match. The default is 3.
- `--search-unstructured-text-dir` (step 5) also searches the raw OCR text for dates, not only the PII
  scrubber's report. If step 4 hasn't run for a file, the miner always falls back to its text (see step 5).

`scripts/scrubbers/scrub_txt_files.sh /workspace/output` is an alternative way to run step 4. It installs
any spaCy models listed in `scripts/scrubbers/config/` first, then runs `pii_scrubber.py` with the default
threshold and `--until-done`, so it scrubs every file rather than one batch. Any options after the output
directory are passed on to `pii_scrubber.py`, for example
`scripts/scrubbers/scrub_txt_files.sh /workspace/output --max-failure-rate 0.1`. It exits with the scrubber's exit
code, so 3 when every file failed.

## Where the results go

Output files are written to the `output` folder in this repository, which you can open from your own
computer as well as from inside the container:

| Path | Contents |
| --- | --- |
| `output/unstructured_text/<document-type>/` | Raw text (step 2), copied out of the PDF or read with OCR, one file per PDF, page or line, named `<input id>-<PDF name>-<page>-<block>.txt` |
| `output/list_replacement_output_file/<document-type>/` | Text after string replacement (step 3) |
| `output/scrubbed_text/<document-type>/scrubbed_<document-type>/` | Text after PII scrubbing (step 4) |
| `output/scrubbed_text/<document-type>/scrubbed_confidence/` | One JSON report per file listing what was detected, with what confidence, and whether it was replaced (step 4) |

OCR confidence scores, where each text came from, and the matched visit dates (step 5) are stored in the
database, not in files. `text_source` in `transcription_output` is `text_layer` for text copied out of the PDF
(which has no `ocr_confidence`), `ocr` for text read with OCR, and `mixed` for a whole PDF read both ways in
`document` mode (its confidence is that of the pages read with OCR). It's empty for text from before issue #82,
which was all OCR. To look at them, open a MySQL prompt from a second terminal on your own computer, using the
password from your `.env`:

```bash
docker exec -it vmrt-emr-process-log-mysql mysql -uroot -p vmrt_emr_transcription
```

```sql
SELECT ocr_output_file, ocr_confidence, text_source FROM transcription_output LIMIT 10;
SELECT subject_id, visit_date, extracted_date FROM transcription_metadata LIMIT 10;
```

Type `exit` to leave the MySQL prompt.

The `output` folder is ignored by git. It contains text from medical records — **never** commit it, email
it, or copy it anywhere it is not supposed to be.

## Stopping, restarting, and starting over

- **To stop**, type `exit` at the container prompt. This shuts down and removes the containers.
- **The database is kept between sessions.** It is stored in a Docker volume (`mysql-data` in
  `docker-compose.yml`) that survives `exit`, `docker compose down` and restarting your computer. The next
  `./run.sh` reconnects to it and only creates the database and tables if they are missing, so you can stop
  part way through a long step and pick up where you left off: rerun the same step, and it skips the files that
  are already done. Sessions before November 2026 each left an unnamed volume behind instead;
  `docker volume ls -f dangling=true` lists them. Check that one doesn't belong to another project before
  deleting it with `docker volume rm`.
- **To open a second terminal** in the running container (to look at files while a step runs, say), run
  this from a new terminal window on your own computer. Do not run `./run.sh` a second time for this: when you
  exit either shell, its `docker compose down` stops the containers under the other one too.
  ```bash
  docker exec -it vmrt-emr-workspace bash
  ```
- **To empty the database** and start over from step 1, run these inside the container. They delete every
  table, including the record of what has been processed, and create them again empty:
  ```bash
  python scripts/database_setup.py drop
  python scripts/database_setup.py install
  ```
  The files in `output/` are not touched. Delete the `output` folder as well if you want those gone too;
  otherwise files from the old run stay next to the new ones.
- **To start completely clean**, including deleting the database itself, exit the container and run this
  from the repository folder on your own computer, then delete the `output` folder and run `./run.sh` again:
  ```bash
  docker compose down --volumes
  ```
- **After updating the code**, a database you kept may need changes by hand. `./run.sh` runs
  `database_setup.py install` each time it starts, which creates missing tables but doesn't add new columns to
  existing ones. (When a change adds a column, add its `ALTER TABLE` to this list.) A database created before
  step 2 started recording failures needs:
  ```sql
  ALTER TABLE transcription_input ADD COLUMN ocr_status VARCHAR(20), ADD COLUMN ocr_error TEXT;
  ```
  and one created before step 4 started recording failures needs the following (step 4 stops with this
  command if the columns are missing):
  ```sql
  ALTER TABLE transcription_output ADD COLUMN pii_scrubber_status VARCHAR(20), ADD COLUMN pii_scrubber_error TEXT;
  ```
  and one created before step 2 started copying text out of PDFs needs the following (steps 2 to 5 and
  `redo_text_layer.py` stop with this command if the column is missing; see also
  [Redoing records after the text layer change](#redoing-records-after-the-text-layer-change)):
  ```sql
  ALTER TABLE transcription_output ADD COLUMN text_source VARCHAR(20);
  ```
  and one created before step 3 started recording failures needs:
  ```sql
  ALTER TABLE string_replacement_completion
    ADD COLUMN status VARCHAR(20) NOT NULL DEFAULT 'success', ADD COLUMN error TEXT;
  ```
  One created before the file path columns were widened to 512 characters stores paths of up to 255, and step 1
  warns about it and skips longer paths. To widen them:
  ```sql
  ALTER TABLE transcription_input MODIFY input_file VARCHAR(512) COLLATE utf8mb4_0900_bin;
  ALTER TABLE transcription_output
    MODIFY ocr_output_file VARCHAR(512), MODIFY list_replacement_output_file VARCHAR(512),
    MODIFY pii_scrubber_output_file VARCHAR(512), MODIFY pii_scrubber_confidence_file VARCHAR(512);
  ```
  And one registered before step 1 took only PDFs also holds every other file in the EMR folders (image viewer
  exports, lock files and so on). Step 1 warns about these; OCR skips them, but they have metadata rows. To
  remove the ones that were never transcribed (metadata first, as it points at the inputs):
  ```sql
  DELETE m FROM transcription_metadata m
    JOIN transcription_input i ON m.input_id = i.id
    LEFT JOIN transcription_output o ON o.input_id = i.id
    WHERE o.id IS NULL AND (LOWER(i.input_file) NOT LIKE '%.pdf' OR i.input_file LIKE '%/.!_%' ESCAPE '!');
  DELETE i FROM transcription_input i
    LEFT JOIN transcription_output o ON o.input_id = i.id
    WHERE o.id IS NULL AND (LOWER(i.input_file) NOT LIKE '%.pdf' OR i.input_file LIKE '%/.!_%' ESCAPE '!');
  ```

## Redoing records after the text layer change

Before issue #82 (November 2026), step 2 read every page with OCR, which gets about 1 number in 11 wrong on pages
whose PDF holds their exact text. `scripts/redo_text_layer.py` sends those records back through the pipeline, so
they're done again from their own text. It looks at every PDF step 2 finished before the change (its outputs have
no `text_source`):

- If at least one of its pages would now be copied out of the PDF, it's **redone**: its rows in
  `transcription_output` and `string_replacement_completion` are deleted, with the text files they point to (OCR,
  replaced and scrubbed text, scrubber report), and so are the visit dates step 5 found in it, leaving one empty
  metadata row with its subject ID. Its `ocr_status` is cleared, so steps 2 to 5 process it again from scratch.
- Otherwise (a scan, say) it **keeps** its outputs, which are marked `text_source = 'ocr'`. So does a damaged PDF
  whose text layer poppler can't read, since step 2 would read every page with OCR too.
- If poppler took too long on a PDF or was killed, the PDF is left as it is, so the next run checks it again. The
  summary counts these (`N left to check again`). If they still can't be read, add `--keep-unreadable` to keep their
  OCR, so the redo can finish.

Each PDF is changed in its own transaction, so it's safe to stop and rerun: it only looks at PDFs it hasn't dealt
with yet. Most of the time afterwards goes to step 4, which rescrubs every redone file.

Run it from the directory step 2 was run from (`/workspace` in the container): it deletes the old text files by the
paths in the database, so a path step 2 stored relative to its directory is only found from there. The summary warns
about any old file it couldn't find.

**On your own database**, inside the container:

1. Make sure no step is running, and that every step has caught up.
2. Add the new column, if your database doesn't have it yet (see [the column list](#stopping-restarting-and-starting-over)):
   `ALTER TABLE transcription_output ADD COLUMN text_source VARCHAR(20);`
3. See what it would do, without changing anything (use the same `--document-type` as your other steps):
   ```bash
   python scripts/redo_text_layer.py --document-type=document --dry-run
   ```
   It logs each PDF it would redo and ends with the counts (`All done! Would redo N PDFs; M kept their OCR ...`).
   On the real records, expect about three-quarters to be redone: 74% of the PDFs were made on a computer
   throughout, and some others partly.
4. Back up the database, since this deletes rows (from your own computer):
   ```bash
   docker exec vmrt-emr-process-log-mysql sh -c 'mysqldump -uroot -p"$MYSQL_ROOT_PASSWORD" vmrt_emr_transcription' > backup-before-redo.sql
   ```
   Keep the backup as carefully as the records themselves: it holds their file paths, which have dog and owner
   names.
5. Redo them:
   ```bash
   python scripts/redo_text_layer.py --document-type=document
   ```
6. Run steps 2 to 5 again as usual. They only pick up the redone PDFs. Optionally, run step 2 once with
   `--retry-failed`: some PDFs that failed OCR (a page too large to render, say) may go through now.

**On Jenkins** (`vmrt-tesseract-pipeline`), the same steps apply to the job's database. Don't use the job's
`fresh-start`: it drops the database, losing everything the redo works from.

1. Wait for the current build to finish, or stop it, so no step is running.
2. Make sure the job's checkout has this change (the job runs whatever its branch has; the workspace image itself
   didn't change).
3. Add the column to the job's database, in its MySQL container on the Jenkins machine (`vmrt-emr-process-log-mysql`
   unless the job names it differently; use the job's database name in place of `vmrt_emr_transcription` if it
   has its own):
   ```bash
   docker exec vmrt-emr-process-log-mysql sh -c 'mysql -uroot -p"$MYSQL_ROOT_PASSWORD" vmrt_emr_transcription \
     -e "ALTER TABLE transcription_output ADD COLUMN text_source VARCHAR(20);"'
   ```
4. Back up that database as in step 4 above.
5. Run `redo_text_layer.py` with `--dry-run`, then for real, in the workspace image the way the job runs its steps
   (same network, `SQL_CONNECTION_STRING`, `/data` mount and `--document-type`), and check the counts it ends with.
6. Start a normal build. Steps 2 to 5 pick up the redone PDFs; everything else is skipped as already done.

## Reference data files

Two different things are called "data" in this project, and it is easy to mix them up:

- `/data` (inside the container) — the raw EMR **PDFs**, from the folder you chose in
  [Quick start step 4](#4-tell-docker-where-your-emr-pdfs-are). Used as the input to
  `create_transcription_process.py`.
- `data/dog_profile.tsv` and `data/vet_visits.tsv` (in this repository's `data` folder, which is
  `/workspace/data` in the container) — tabular GRLS exports used by `replace_strings.py` and
  `visit_date_miner.py`. The `data` folder is ignored by git and **not included in this repository**.

Both files must be tab-separated with a header row. Expected columns:

- `dog_profile.tsv`: `subject_id`, `sex_status`, `birth_date`, `enrolled_date`, `study_status`,
  `dog_was_euthanized`, `death_date`, `spay_neuter_date`. The pipeline itself reads `subject_id`,
  `birth_date`, and `death_date`.
- `vet_visits.tsv`: `visit_date`, plus the dog's ID in a column named `grls_id` (or `subject_id`), written
  in the same `094-######` form used in the EMR folder names.

## Troubleshooting

**`./run.sh: Permission denied`** — run `bash run.sh` instead.

**`grep: .env: No such file or directory`** or **`Please set the SQL_PASSWORD variable`** — you have not
created `.env` yet, or `SQL_PASSWORD` is empty. See
[Quick start step 2](#2-create-your-env-file).

**`Cannot connect to the Docker daemon`** — Docker is not running. Start Docker Desktop and try again.

**`Waiting for database container to start...`** — a handful of these lines (with a MySQL error above each)
is normal while the database boots. If it reaches `Timeout waiting for database container`, run
`docker compose down` and then `./run.sh` again.

**An error mentioning `emr-source` and `no such file or directory`** — the path in `docker-compose.yml`
does not exist. Check the spelling, the `\ ` before each space, and that the folder is really there (for
Dropbox, that it has finished syncing).

**`ls /data` is empty or shows the wrong folder after you changed the path** — Docker remembers the old
location. Exit the container, then run:

```bash
docker compose down
docker volume rm vmrt_tesseract_utilities_emr-source
./run.sh
```

**`Access denied for user 'root'`** — the password in `SQL_CONNECTION_STRING` does not match
`SQL_PASSWORD` in your `.env`. Or you changed the password after the database was first created: MySQL sets
the root password only when it creates the database volume, and keeps the old one after that. Put the old
password back in `.env`, or delete the volume to start clean (see
[Stopping, restarting, and starting over](#stopping-restarting-and-starting-over)).

**Step 1 finishes instantly and adds nothing** — no folder under `/data` has a subject ID
(`094-` and six digits) in its name. Check `ls /data`.

**A later step finds 0 files or finishes without doing anything** — the step before it has not been run, it
has already processed every file (the database is kept between sessions), the database was emptied or deleted
(go back to step 1), or you used a different document type from the one in step 1.

**`python: command not found` or `No module named ...`** — you are running the command on your own
computer rather than inside the container. The prompt should end in `/workspace$`.

## Working with git

If you are new to git, these are the only commands you need to use this project:

- **Get the latest version** of the code (run from the repository folder, outside the container):
  ```bash
  git pull
  ```
  `./run.sh` also downloads the latest workspace image each time it starts, so you don't need to do anything
  extra to get updated tools.
- **See what you have changed:**
  ```bash
  git status
  ```
  `docker-compose.yml` will show as modified because of the path you set in the Quick start. That is fine;
  leave it that way. `.env`, `data/`, and `output/` will not appear at all, because git is told to ignore
  them.
- **If `git pull` refuses** because of your change to `docker-compose.yml`, set it aside, pull, and put it
  back:
  ```bash
  git stash
  git pull
  git stash pop
  ```

Things that must never be committed or pushed: your `.env` file, anything in `data/` or `output/`, any EMR
or text taken from one, and your personal path in `docker-compose.yml`. If you plan to contribute code,
make your changes on a new branch (`git switch -c my-change`) and add files by name (`git add path/to/file`)
rather than with `git add .`, so nothing extra is swept in.

## Development

- **Tests**: `pytest` (configured via `pytest.ini`). The test suite mocks the database, and the tests that need
  packages only installed in the image (such as the PII scrubber tests) are skipped outside it, so it can be run
  on your own computer without Docker:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements/pytest_requirements.txt
  pytest
  ```
  Run a single test with `pytest tests/pytests/string_replacer_test.py::test_replace_single_string`.
- **Coverage**: add `--cov` to a pytest command to see which lines no test runs (configured in
  `pyproject.toml`; it covers `vmrt_tesseract_utilities/` and `scripts/`), for example `pytest --cov`. The
  `Missing` column lists the line numbers. Outside the image the tests that need the image's packages are
  skipped, so their code shows as not covered. For the real numbers, run it inside the image. The container's
  user can't write to your repository folder, so `COVERAGE_FILE` puts coverage's data file in the container
  instead:
  ```bash
  docker run --rm --user 1234:1234 -v "$PWD:/workspace" -e COVERAGE_FILE=/tmp/.coverage ghcr.io/morrisanimalfoundation/vmrt_tesseract_utilities:main sh -c "pip install --user -r requirements/pytest_requirements.txt && python -m pytest -p no:cacheprovider --cov"
  ```
  CI does the same and shows the per-file totals in each `Docker Image` run's summary. There is no minimum yet.
- **Pipeline test**: `tests/pipeline_test.py` runs all five pipeline steps in document and page mode against a
  real MySQL database, on synthetic records for made-up dogs, and checks that every step filled in its database
  columns, removed what it should and found the planted visit dates. It takes under a minute. To run it locally,
  from the repository folder (it uses its own MySQL container and network, separate from `./run.sh`'s):
  ```bash
  docker network create vmrt-pipeline-test
  docker run -d --name vmrt-pipeline-mysql --network vmrt-pipeline-test -e MYSQL_ROOT_PASSWORD=test -e MYSQL_DATABASE=vmrt_emr_transcription mysql:8.0 --default-authentication-plugin=mysql_native_password
  docker run --rm --user 1234:1234 --network vmrt-pipeline-test -v "$PWD:/workspace:ro" -e SQL_CONNECTION_STRING=mysql+pymysql://root:test@vmrt-pipeline-mysql:3306/vmrt_emr_transcription ghcr.io/morrisanimalfoundation/vmrt_tesseract_utilities:main python tests/pipeline_test.py
  docker rm -f vmrt-pipeline-mysql && docker network rm vmrt-pipeline-test
  ```
  It refuses to run against a database that already has data in it, so recreate the MySQL container before
  running it again. Test PDFs, here and in the OCR tests, are generated by `tests/synthetic_pdfs.py`; use it for
  any new test that needs one, and never use real records. It makes scanned pages (`SyntheticPage`, images only)
  and born-digital ones (`DigitalPage`, real text), which can also have a scanned image on them, invisible text
  (like a scanner's own OCR layer), or a broken font encoding that copies out as symbols.
- **Text layer**: `tests/pytests/text_layer_test.py` checks which pages `vmrt_tesseract_utilities/text_layer.py`
  says can use the PDF's own text instead of OCR, on each kind of generated page (see #82).
- **OCR accuracy**: `tests/pytests/ocr_accuracy_test.py` compares OCR text with the known text of generated pages
  (paragraphs, a table, small print, and every orientation), so an update that makes OCR worse fails the tests,
  not only one that breaks it. It runs inside the image with the rest of the test suite.
- **Linting**: `./sort_and_lint.sh` runs `isort` and `flake8` (line length is not enforced). Install
  dependencies first with `pip install -r requirements/ci_requirements.txt`.
- Both checks run automatically on every pull request to `main`. Pull requests that change code, tests, or the
  image also run the tests inside the image (see **Docker image** below), with the exact package versions the
  pipeline uses. To do the same locally, run this from the repository folder (after `./run.sh --build`, it uses
  your local build, which has the same name):
  ```bash
  docker run --rm --user 1234:1234 -v "$PWD:/workspace" ghcr.io/morrisanimalfoundation/vmrt_tesseract_utilities:main sh -c "pip install --user -r requirements/pytest_requirements.txt && python -m pytest -rs -p no:cacheprovider"
  ```
- **Docker image**: `./run.sh` downloads a prebuilt image from
  `ghcr.io/morrisanimalfoundation/vmrt_tesseract_utilities`. The image holds the tools and Python packages
  only; the code is mounted from your copy of the repository, so code changes never need a new image. The
  `Docker Image` workflow (`.github/workflows/docker_image.yaml`) rebuilds and publishes it when `Dockerfile`
  or the requirements change on `main`, and weekly (from scratch, with Debian's latest security fixes). Pull
  requests that touch those files, the code or the tests are built and checked with `tests/docker_smoke_test.py`,
  the full test suite (which fails if any test is skipped) and the pipeline test (below), but not published.
  If you are changing `Dockerfile`, `requirements.in`, or `requirements.txt`, use `./run.sh --build` to build
  the image locally instead (a few minutes), and run the smoke test from the repository folder:
  ```bash
  docker run --rm --user 1234:1234 -v "$PWD:/workspace" ghcr.io/morrisanimalfoundation/vmrt_tesseract_utilities:main python tests/docker_smoke_test.py
  ```
  Each published image is tagged `main` and `sha-<commit>` (the first 7 characters of the commit it was built
  from). Use a `sha-` tag when you need exactly the same image every time. To check that an image was built by
  this repository's workflow, run:
  ```bash
  gh attestation verify oci://ghcr.io/morrisanimalfoundation/vmrt_tesseract_utilities:main -R morrisanimalfoundation/vmrt_tesseract_utilities
  ```
- **Security**: pull requests that build the image, including code and test changes, fail if it has a critical
  vulnerability with a fix available. Every published image (amd64 and arm64) is scanned too, and its high and critical findings that
  have a fix appear under the repository's **Security → Code scanning** tab. When a pinned Python package gets a known vulnerability
  with a fix, Dependabot opens a pull request that updates it in `requirements.in` and `requirements.txt`.
- **Dependencies**: `requirements.in` lists the direct dependencies and `requirements.txt` is generated from
  it, so don't edit `requirements.txt` by hand. To regenerate it, run this from the repository folder, outside
  the container (it uses the same Python version as the Docker image):
  ```bash
  docker run --rm -v "$PWD:/src" -w /src python:3.11-slim sh -c "pip install -q pip-tools==7.6.2 && pip-compile --strip-extras requirements.in"
  ```
  Existing pins are kept; add `--upgrade` only when you mean to update them. Keep `presidio_analyzer[transformers]`
  and `torch` in `requirements.in` (the PII scrubber needs them) and keep the CPU-only PyTorch index line at the
  top, which stops `torch` from pulling in several GB of CUDA libraries. The `Requirements Check` workflow fails
  a pull request if a change to `requirements.in` (a package added, removed, or given a different version) isn't
  reflected in `requirements.txt`. It can't tell when a pin was edited by hand in `requirements.txt` to another
  version that still fits, so always regenerate the file with the command above.
  `requirements/pytest_requirements.txt` pins only the test tools and takes every other version from
  `requirements.txt`, so a version change there applies to the tests too.
- **Updating the PII scrubber's model**: the image contains one fixed revision of the
  `StanfordAIMI/stanford-deidentifier-base` model from Hugging Face, so the scrubber only changes when we choose,
  and it never downloads anything at run time (`HF_HUB_OFFLINE=1`). To move to a newer revision on purpose:
  1. On the model's Hugging Face page, open **Files and versions**, pick the commit and copy its full hash.
     Check which files it has: the `Dockerfile` downloads `config.json`, `pytorch_model.bin`,
     `special_tokens_map.json`, `tokenizer_config.json` and `vocab.txt`.
  2. Print the files' SHA-256 checksums (replace `<hash>` with the commit hash):
     ```bash
     for f in config.json pytorch_model.bin special_tokens_map.json tokenizer_config.json vocab.txt; do
       echo "$(curl -fsSL https://huggingface.co/StanfordAIMI/stanford-deidentifier-base/resolve/<hash>/$f | sha256sum | cut -d' ' -f1) $f"
     done
     ```
  3. In `Dockerfile`, set `SCRUBBER_MODEL_REVISION` to the hash and replace the checksums listed for the model's
     files. Build with `./run.sh --build` and run the tests inside the image (see above).
  4. `tests/pytests/pii_scrubber_test.py` fails until `BASELINE_MODEL` names the new revision. Before changing
     it, check whether the new revision scrubs worse (identifiers that leak, medical text removed), then update
     `BASELINE_MODEL` and, if they changed, `BASELINE_COUNTS`.

  The scrubber's config (`scripts/scrubbers/config/stanford-deidentifier-base_nlp.yaml`) points at the folder the
  model is saved in, so it needs an image built from this repository's `Dockerfile` of November 2026 or later.
  On an older image (such as a `sha-` tag from before then), the scrubber stops with an error saying the model
  folder doesn't exist. `./run.sh` pulls the latest image every time it starts.

## License

Apache-2.0. See [LICENSE](LICENSE).
