"""
Tests for the status handling OCR and the PII scrubber share (vmrt_tesseract_utilities.processing_status).

They use TranscriptionInput's ocr_status and ocr_error columns; the scrubber's columns work the same way.
"""

import logging

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from vmrt_tesseract_utilities.database import Base, TranscriptionInput
from vmrt_tesseract_utilities.processing_status import (CUT_SHORT_MARKER,
                                                        MAX_ERROR_LENGTH,
                                                        STATUS_FAILED,
                                                        STATUS_RETRYING,
                                                        STATUS_STARTED,
                                                        STATUS_SUCCESS,
                                                        StatusColumns,
                                                        cut_error,
                                                        mark_started,
                                                        mark_success,
                                                        record_failure,
                                                        was_cut_short_twice)

COLUMNS = StatusColumns(status='ocr_status', error='ocr_error')


@pytest.fixture
def session(tmp_path):
    """
    A session on a SQLite database holding one PDF, a.pdf, that hasn't been tried.
    """
    engine = create_engine(f'sqlite:///{tmp_path}/test.db')
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(TranscriptionInput(document_type='document', input_file='a.pdf'))
        session.commit()
        yield session


def _row(session):
    return session.query(TranscriptionInput).one()


def _saved(session) -> tuple:
    """
    The PDF's status and error as saved in the database, not as held in the session.
    """
    with Session(session.get_bind()) as other:
        row = other.query(TranscriptionInput).one()
        return row.ocr_status, row.ocr_error


def test_cut_error_leaves_a_short_error_alone():
    """cut_error returns an error that fits unchanged."""
    assert cut_error('e' * MAX_ERROR_LENGTH) == 'e' * MAX_ERROR_LENGTH


def test_cut_error_cuts_a_long_error():
    """cut_error keeps the start of a long error and marks it as cut short."""
    assert cut_error('e' * (MAX_ERROR_LENGTH + 1)) == 'e' * MAX_ERROR_LENGTH + CUT_SHORT_MARKER


@pytest.mark.parametrize('status, retry_failed, expected', [
    (None, False, False),
    (STATUS_STARTED, False, False),
    (STATUS_RETRYING, False, True),
    (STATUS_RETRYING, True, False),
    (STATUS_FAILED, False, False),
])
def test_was_cut_short_twice(session, status, retry_failed, expected):
    """Only a RETRYING file, without --retry-failed, counts as cut short twice."""
    row = _row(session)
    row.ocr_status = status
    assert was_cut_short_twice(row, COLUMNS, retry_failed) is expected


@pytest.mark.parametrize('status, expected', [
    (None, STATUS_STARTED),
    (STATUS_FAILED, STATUS_STARTED),
    (STATUS_STARTED, STATUS_RETRYING),
    (STATUS_RETRYING, STATUS_RETRYING),
])
def test_mark_started(session, caplog, status, expected):
    """
    mark_started saves a file as STARTED, or RETRYING if a run was cut short on it, clears its old error, and
    commits straight away.
    """
    row = _row(session)
    row.ocr_status, row.ocr_error = status, 'Old error'
    session.commit()

    with caplog.at_level(logging.WARNING, logger='import_utility'):
        mark_started(session, row, COLUMNS, 'a.pdf', 'reading')

    assert _saved(session) == (expected, None)
    tried_again = 'a.pdf: an earlier run was cut short while reading it, so it is tried once more.'
    assert (tried_again in caplog.text) is (expected == STATUS_RETRYING)


def test_mark_success_clears_the_error(session):
    """mark_success sets SUCCESS and clears an error another run saved meanwhile, leaving the commit to the caller."""
    row = _row(session)
    row.ocr_status, row.ocr_error = STATUS_FAILED, 'Saved by another run'
    session.commit()

    mark_success(row, COLUMNS)

    assert _saved(session) == (STATUS_FAILED, 'Saved by another run')
    session.commit()
    assert _saved(session) == (STATUS_SUCCESS, None)


def test_record_failure_saves_the_error_cut_short(session, caplog):
    """
    record_failure logs the failure, lists the whole error, and saves the file as FAILED with the error cut short.
    """
    row = _row(session)
    failures = []
    error = 'ValueError: ' + 'x' * 100_000

    with caplog.at_level(logging.ERROR, logger='import_utility'):
        record_failure(session, row, COLUMNS, 'a.pdf', 'transcribe', error, failures)

    assert failures == [('a.pdf', error)]
    assert 'Failed to transcribe a.pdf: ValueError: xxx' in caplog.text
    assert _saved(session) == (STATUS_FAILED, cut_error(error))


def test_record_failure_discards_what_wasnt_committed(session):
    """record_failure discards the file's uncommitted changes before saving the failure."""
    row = _row(session)
    row.input_file = 'changed.pdf'

    record_failure(session, row, COLUMNS, 'a.pdf', 'transcribe', 'ValueError: bad', [])

    assert session.query(TranscriptionInput.input_file).scalar() == 'a.pdf'
    assert _saved(session) == (STATUS_FAILED, 'ValueError: bad')


def test_record_failure_that_cant_be_saved_is_logged(session, monkeypatch, caplog):
    """
    If the failure can't be saved, record_failure logs it, still lists the failure, and leaves the session usable.
    """
    row = _row(session)
    row.ocr_status = STATUS_STARTED
    session.commit()
    real_commit = Session.commit

    def commit(self):
        if any(getattr(dirty, 'ocr_status', None) == STATUS_FAILED for dirty in self.dirty):
            raise OperationalError('UPDATE', {}, Exception('Lost connection'))
        real_commit(self)

    monkeypatch.setattr(Session, 'commit', commit)
    failures = []

    with caplog.at_level(logging.ERROR, logger='import_utility'):
        record_failure(session, row, COLUMNS, 'a.pdf', 'transcribe', 'ValueError: bad', failures)

    assert failures == [('a.pdf', 'ValueError: bad')]
    assert 'Could not save the failure of a.pdf: OperationalError' in caplog.text
    assert _saved(session) == (STATUS_STARTED, None)
    assert _row(session).ocr_status == STATUS_STARTED
