"""
The started/retrying/failed status handling shared by the steps that record each file's result in the database:
OCR (`transcribe_pdfs.py`, in `transcription_input.ocr_status`) and PII scrubbing (`pii_scrubber.py`, in
`transcription_output.pii_scrubber_status`).

A file is saved as STARTED before it's processed, so a run that's killed part way through it (by running out of
memory, or a stopped build) leaves a record of it. A later run tries a STARTED file once more, as RETRYING, and if
that attempt is cut short too, marks it FAILED instead of trying again, so one file that always gets its run killed
can't stop every later run. A file ends as SUCCESS, or FAILED with its error. NULL means it hasn't been tried.

Each step keeps its own columns (see StatusColumns) and messages, such as the error for a file cut short twice.
"""

from dataclasses import dataclass

from vmrt_tesseract_utilities.logging import stdout_logger

STATUS_STARTED = 'started'
STATUS_RETRYING = 'retrying'
STATUS_SUCCESS = 'success'
STATUS_FAILED = 'failed'

# The most characters of an error that are saved, well within a MySQL TEXT column's 65,535 bytes.
MAX_ERROR_LENGTH = 10_000

# Added to an error that was cut to MAX_ERROR_LENGTH.
CUT_SHORT_MARKER = '... (cut short)'


@dataclass(frozen=True)
class StatusColumns:
    """
    The names of the attributes a step saves a file's status and error in.

    Attributes
    ----------
    status : str
        The status attribute, e.g. 'ocr_status'.
    error : str
        The error attribute, e.g. 'ocr_error'.
    """
    status: str
    error: str


def cut_error(error: str) -> str:
    """
    Cuts an error to MAX_ERROR_LENGTH characters, so it fits in the database's TEXT column.

    Parameters
    ----------
    error : str
        The error.

    Returns
    -------
    str
        The error, or its first MAX_ERROR_LENGTH characters followed by CUT_SHORT_MARKER.

    Examples
    --------
    >>> cut_error('ValueError: bad page')
    'ValueError: bad page'
    >>> len(cut_error('x' * 20_000)) == MAX_ERROR_LENGTH + len(CUT_SHORT_MARKER)
    True
    """
    if len(error) > MAX_ERROR_LENGTH:
        return error[:MAX_ERROR_LENGTH] + CUT_SHORT_MARKER
    return error


def was_cut_short_twice(row, columns: StatusColumns, retry_failed: bool) -> bool:
    """
    Whether a file was cut short on its retry too, so it should be marked failed instead of processed again.

    Parameters
    ----------
    row
        The file's database row.
    columns : StatusColumns
        Where the step saves the status.
    retry_failed : bool
        Whether --retry-failed was passed, which processes the file again instead.

    Returns
    -------
    bool
        True if the file is RETRYING and --retry-failed wasn't passed.
    """
    return getattr(row, columns.status) == STATUS_RETRYING and not retry_failed


def mark_started(session, row, columns: StatusColumns, name: str, doing: str) -> None:
    """
    Saves a file as STARTED, or as RETRYING if an earlier run was cut short on it, before it's processed.

    Committed straight away, so the record is still there if this run is killed part way through the file. An
    error from an earlier attempt is cleared, since it doesn't describe this one.

    Parameters
    ----------
    session : Session
        The open database session.
    row
        The file's database row.
    columns : StatusColumns
        Where the step saves the status and error.
    name : str
        The file, as named in the log.
    doing : str
        What the step does to the file, for the log, e.g. 'reading'.
    """
    if getattr(row, columns.status) in (STATUS_STARTED, STATUS_RETRYING):
        stdout_logger.warning(f'{name}: an earlier run was cut short while {doing} it, so it is tried once more.')
        setattr(row, columns.status, STATUS_RETRYING)
    else:
        setattr(row, columns.status, STATUS_STARTED)
    setattr(row, columns.error, None)
    session.commit()


def mark_success(row, columns: StatusColumns) -> None:
    """
    Sets a file's status to SUCCESS and clears its error, for the caller to commit with the file's results.

    The error was cleared when the file was started, but it's cleared again in case another run saved one since, so
    a success never carries an error.

    Parameters
    ----------
    row
        The file's database row.
    columns : StatusColumns
        Where the step saves the status and error.
    """
    setattr(row, columns.status, STATUS_SUCCESS)
    setattr(row, columns.error, None)


def record_failure(session, row, columns: StatusColumns, name: str, verb: str, error: str,
                   failures: list[tuple[str, str]]) -> None:
    """
    Logs that a file failed, adds it to the run's failures, and saves it as FAILED with its error.

    The session is rolled back first, which discards everything not yet committed in it, not only this file's
    changes. The error is listed in full but saved cut to MAX_ERROR_LENGTH, so a very long one still fits its
    column. If the failure can't be saved, that's logged and the run carries on: the file is left as it was saved
    when it was started, so a later run tries it again.

    Parameters
    ----------
    session : Session
        The open database session.
    row
        The file's database row.
    columns : StatusColumns
        Where the step saves the status and error.
    name : str
        The file, as named in the log and the list of failures.
    verb : str
        What the step does to a file, for the log, e.g. 'transcribe'.
    error : str
        The error.
    failures : list[tuple[str, str]]
        The run's (file, error) failures, added to.
    """
    stdout_logger.error(f'Failed to {verb} {name}: {error}')
    failures.append((name, error))
    session.rollback()
    setattr(row, columns.status, STATUS_FAILED)
    setattr(row, columns.error, cut_error(error))
    try:
        session.commit()
    except Exception as e:
        session.rollback()
        stdout_logger.error(f'Could not save the failure of {name}: {type(e).__name__}: {e}')
