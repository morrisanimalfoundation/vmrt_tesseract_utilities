import logging
import multiprocessing
import os
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from scripts import replace_strings
from vmrt_tesseract_utilities.database import (Base,
                                               StringReplacementCompletion,
                                               TranscriptionInput,
                                               TranscriptionOutput)
from vmrt_tesseract_utilities.string_replacer import StringReplacer

"""
Tests that `replace_strings` builds its StringReplacer once per worker per run, through the pool's initializer, and
that the files' tasks don't carry the target list (#73).
"""

START_METHODS = [method for method in ('fork', 'spawn', 'forkserver')
                 if method in multiprocessing.get_all_start_methods()]


@pytest.fixture
def builds(monkeypatch):
    """
    Counts the StringReplacers this process builds.
    """
    built = []

    class CountingReplacer(StringReplacer):
        def __init__(self, *args, **kwargs):
            built.append(args)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(replace_strings, 'StringReplacer', CountingReplacer)
    return built


@pytest.fixture
def db_url(monkeypatch, tmp_path):
    """
    A SQLite database in a file, found through SQL_CONNECTION_STRING as on MySQL, so worker processes can open it.

    Workers that are forked or spawned see this test's SQL_CONNECTION_STRING. Forkserver workers don't if an
    earlier test started the forkserver, so tests whose forkserver workers use the database pass the URL to them
    in their initializer.
    """
    url = f'sqlite:///{tmp_path}/test.db'
    monkeypatch.setenv('SQL_CONNECTION_STRING', url)
    Base.metadata.create_all(create_engine(url))
    return url


def _add_outputs(db_url, tmp_path, names) -> None:
    """
    Adds a transcription output with an OCR text file for each name.
    """
    with Session(create_engine(db_url)) as session:
        for name in names:
            path = tmp_path / 'ocr' / f'{name}.txt'
            path.parent.mkdir(exist_ok=True)
            path.write_text(f'{name} saw Max and Maxwell today.')
            session.add(TranscriptionOutput(transcription_input=TranscriptionInput(input_file=f'{name}.pdf',
                                                                                   document_type='document'),
                                            ocr_output_file=str(path)))
        session.commit()


def _args(tmp_path, **overrides) -> Namespace:
    """
    The args a run gets, with its pass created.
    """
    args = Namespace(data_file='names.tsv', key_column='name', replacement_string='<NAME>',
                     output_dir=str(tmp_path / 'out'), document_type='document', chunk_size=100, debug_sql=False,
                     max_workers=2, no_multiprocessing=False, until_done=False, retry_failed=False)
    vars(args).update(overrides)
    pass_hash, targets = replace_strings.make_pass_hash(['Maxwell', 'Max'], args.replacement_string)
    args.replacement_pass_id = replace_strings.get_or_create_pass(args, pass_hash, len(targets))
    return args


def _replaced(tmp_path) -> dict:
    """
    The text of each replaced file, by name.
    """
    folder = tmp_path / 'out' / 'list_replacement_output_file' / 'document'
    return {path.stem: path.read_text() for path in sorted(folder.glob('*.txt'))}


def _statuses(db_url) -> list:
    with Session(create_engine(db_url)) as session:
        return sorted(c.status for c in session.query(StringReplacementCompletion))


def test_make_pass_hash_builds_no_replacer(builds):
    """
    Test that working out the pass hash doesn't build a replacer, so it doesn't compile a pattern for every target.
    """
    replace_strings.make_pass_hash(['Max', '', 'Maxwell'], '<NAME>')

    assert builds == []


@pytest.mark.parametrize('targets', [['Maxwell', 'Max'], ['Max', '', 'Maxwell'], ['  ', 'Rex', '\t', 'Max'], ['']])
def test_pass_hash_targets_are_the_ones_the_replacer_replaces(targets):
    """
    Test that the targets the pass is recorded with are exactly the ones a replacer built from the same list
    replaces, in the same order, so the pass hash and the replacement can't disagree.
    """
    _, hashed = replace_strings.make_pass_hash(targets, '<NAME>')

    assert hashed == StringReplacer(targets, '<NAME>').target_strings


def test_a_run_without_multiprocessing_builds_one_replacer_for_every_chunk(db_url, tmp_path, builds):
    """
    Test that a --no-multiprocessing run over several chunks builds a single replacer and uses it for every file.
    """
    _add_outputs(db_url, tmp_path, ['a', 'b', 'c', 'd', 'e'])
    args = _args(tmp_path, no_multiprocessing=True, until_done=True, chunk_size=2)

    assert replace_strings.run_pass(args, ['Maxwell', 'Max']) == 0

    assert len(builds) == 1
    assert _replaced(tmp_path) == {name: f'{name} saw <NAME> and <NAME> today.' for name in 'abcde'}


def _init_worker_with_db(db_url: str, target_strings, replacement_string):
    """
    Runs in each worker when it starts: points it at the test's database, then starts it with the real init_worker.

    A forkserver started by an earlier test keeps the environment it was started with, so without this its workers
    wouldn't see this test's SQL_CONNECTION_STRING.
    """
    os.environ['SQL_CONNECTION_STRING'] = db_url
    replace_strings.init_worker(target_strings, replacement_string)


def test_a_run_with_multiprocessing_replaces_every_file(db_url, tmp_path, monkeypatch):
    """
    Test that a run in worker processes, started the platform's default way, over several chunks with one pool,
    replaces and records every file.
    """
    _add_outputs(db_url, tmp_path, ['a', 'b', 'c', 'd', 'e'])
    args = _args(tmp_path, until_done=True, chunk_size=2)
    pools = []

    def make_executor(args, target_strings):
        pools.append(ProcessPoolExecutor(max_workers=args.max_workers, initializer=_init_worker_with_db,
                                         initargs=(db_url, target_strings, args.replacement_string)))
        return pools[-1]

    monkeypatch.setattr(replace_strings, 'make_executor', make_executor)

    assert replace_strings.run_pass(args, ['Maxwell', 'Max']) == 0

    # One pool for all three chunks, shut down at the end of the run.
    assert len(pools) == 1
    with pytest.raises(RuntimeError, match='after shutdown'):
        pools[0].submit(os.getpid)

    assert _replaced(tmp_path) == {name: f'{name} saw <NAME> and <NAME> today.' for name in 'abcde'}
    assert _statuses(db_url) == ['success'] * 5


def test_tasks_carry_only_the_file_and_the_args(tmp_path):
    """
    Test that the work sent to the pool for each file is the file and the args, without the target list.
    """
    sent = []

    class RecordingExecutor:
        def map(self, fn, *iterables):
            sent.append((fn, [list(iterable) for iterable in iterables]))
            return []

    batch = [MagicMock(name='a'), MagicMock(name='b')]
    args = Namespace(chunk_size=100, replacement_string='<NAME>')

    replace_strings.scrub_and_write_files(batch, args, executor=RecordingExecutor())

    [(fn, iterables)] = sent
    assert fn is replace_strings.process_file_in_worker
    assert iterables == [batch, [args, args]]


def test_scrub_and_write_files_needs_an_executor_or_a_replacer():
    """
    Test that processing files with neither workers nor a replacer is refused, rather than failing every file.
    """
    with pytest.raises(ValueError, match='executor or a replacer'):
        replace_strings.scrub_and_write_files([MagicMock()], Namespace(chunk_size=100))


def test_a_worker_not_started_by_make_executor_says_so():
    """
    Test that a worker task with no replacer fails with a clear error instead of an AttributeError on None.
    """
    with pytest.raises(RuntimeError, match='make_executor'):
        replace_strings.process_file_in_worker(MagicMock(), Namespace())


def _worker_replacer_report(_):
    """
    Runs in a worker: how the worker was started, and the targets and replacement of the replacer it holds.
    """
    replacer = replace_strings._worker_replacer
    return type(multiprocessing.current_process()), replacer.target_strings, replacer.replacement_string


@pytest.mark.parametrize('start_method', START_METHODS)
def test_make_executor_gives_each_worker_the_run_s_replacer(tmp_path, start_method):
    """
    Test that every worker of the pool make_executor creates holds a replacer for the run's targets and replacement,
    however the workers are started.
    """
    args = Namespace(max_workers=2, replacement_string='<NAME>')
    context = multiprocessing.get_context(start_method)
    executor = replace_strings.make_executor(args, ['Maxwell', '', 'Max'], context)
    with executor:
        reports = list(executor.map(_worker_replacer_report, range(4)))

    assert {(process, tuple(targets), replacement) for process, targets, replacement in reports} == {
        (context.Process, ('Maxwell', 'Max'), '<NAME>')}


def _counting_init_worker(db_url: str, record: str, target_strings, replacement_string):
    """
    Runs in each worker when it starts: records each replacer the worker builds from then on, by process id, in
    the record file, then starts the worker with the test's database and the real init_worker.
    """
    class CountingReplacer(StringReplacer):
        def __init__(self, *args, **kwargs):
            with open(record, 'a') as f:
                f.write(f'{os.getpid()}\n')
            super().__init__(*args, **kwargs)

    replace_strings.StringReplacer = CountingReplacer
    _init_worker_with_db(db_url, target_strings, replacement_string)


@pytest.mark.parametrize('start_method', START_METHODS)
def test_each_worker_builds_the_replacer_exactly_once_for_all_its_files(db_url, tmp_path, start_method):
    """
    Test that each worker builds one replacer when it starts and none while processing files, under fork, spawn and
    forkserver, and that more than one worker took part.
    """
    _add_outputs(db_url, tmp_path, ['a', 'b', 'c', 'd', 'e', 'f'])
    args = _args(tmp_path, chunk_size=2)
    record = tmp_path / 'builds.txt'
    record.touch()
    executor = ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context(start_method),
                                   initializer=_counting_init_worker,
                                   initargs=(db_url, str(record), ['Maxwell', 'Max'], '<NAME>'))
    with executor:
        # Three chunks through the same pool, as with --until-done.
        while files := replace_strings.get_files_to_process(args):
            assert replace_strings.scrub_and_write_files(files, args, executor) == []

    pids = record.read_text().split()
    builds_by_worker = {pid: pids.count(pid) for pid in pids}
    assert len(builds_by_worker) > 1
    assert set(builds_by_worker.values()) == {1}
    assert str(os.getpid()) not in builds_by_worker
    assert _replaced(tmp_path) == {name: f'{name} saw <NAME> and <NAME> today.' for name in 'abcdef'}


# A target that isn't text can't be built into a replacer, however the workers are started: it has no .strip().
UNBUILDABLE_TARGETS = ['Max', 123]


def test_init_worker_logs_why_the_replacer_cant_be_built(caplog):
    """
    Test that a worker that can't build the replacer logs the reason before failing, since the run's own error only
    says that a worker stopped.
    """
    with caplog.at_level(logging.ERROR, logger='import_utility'), pytest.raises(AttributeError):
        replace_strings.init_worker(UNBUILDABLE_TARGETS, '<NAME>')

    assert ("A worker couldn't build the string replacer, so the run stops: AttributeError: 'int' object has no "
            "attribute 'strip'") in caplog.text
    # It failed before being set, so this process still has no replacer.
    assert replace_strings._worker_replacer is None


@pytest.mark.parametrize('start_method', START_METHODS)
def test_a_replacer_that_cant_be_built_breaks_the_pool(db_url, tmp_path, start_method):
    """
    Test that if the workers can't build the replacer, processing stops with an error instead of failing every file
    one by one, and no file is recorded, under fork, spawn and forkserver.
    """
    _add_outputs(db_url, tmp_path, ['a', 'b'])
    args = _args(tmp_path)
    files = replace_strings.get_files_to_process(args)
    executor = replace_strings.make_executor(args, UNBUILDABLE_TARGETS, multiprocessing.get_context(start_method))

    with executor, pytest.raises(BrokenProcessPool):
        replace_strings.scrub_and_write_files(files, args, executor)

    assert _statuses(db_url) == []
    assert not Path(tmp_path / 'out' / 'list_replacement_output_file').exists()


@pytest.mark.parametrize('no_multiprocessing, error', [(False, BrokenProcessPool), (True, AttributeError)])
def test_a_run_whose_replacer_cant_be_built_stops_with_an_error(db_url, tmp_path, no_multiprocessing, error):
    """
    Test that a whole run stops with an error when the replacer can't be built, with and without multiprocessing,
    so the script exits with code 1 instead of recording every file as failed.
    """
    _add_outputs(db_url, tmp_path, ['a', 'b'])
    args = _args(tmp_path, no_multiprocessing=no_multiprocessing)

    with pytest.raises(error):
        replace_strings.run_pass(args, UNBUILDABLE_TARGETS)

    assert _statuses(db_url) == []
