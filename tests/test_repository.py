import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

import edurag.repository as repository
from edurag.models import Base, Job, Playlist, Video


@pytest.fixture
def session_factory(monkeypatch):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr(repository, "get_session_factory", lambda: factory)
    yield factory
    engine.dispose()


def _record(playlist_id, videos):
    return {
        "id": playlist_id,
        "title": f"Playlist {playlist_id}",
        "videos": videos,
    }


def _video(video_id):
    return {"video_id": video_id, "title": f"Video {video_id}"}


def test_resubmitting_playlist_reuses_playlist_video_and_job_rows(session_factory):
    record = _record("PLAAAAAAAAAA", [_video("video000001"), _video("video000002")])

    repository.persist_playlist(record)
    repository.persist_playlist(record)
    first_job = repository.create_or_reuse_job(record["id"])
    second_job = repository.create_or_reuse_job(record["id"])

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Playlist)) == 1
        assert session.scalar(select(func.count()).select_from(Video)) == 2
        assert session.scalar(select(func.count()).select_from(Job)) == 1
        assert first_job["id"] == second_job["id"]


def test_same_video_can_belong_to_multiple_playlists(session_factory):
    shared = _video("video000001")
    repository.persist_playlist(_record("PLAAAAAAAAAA", [shared]))
    repository.persist_playlist(_record("PLBBBBBBBBBB", [shared]))

    with session_factory() as session:
        video = session.scalar(
            select(Video).where(Video.youtube_video_id == "video000001")
        )
        assert session.scalar(select(func.count()).select_from(Video)) == 1
        assert len(video.playlists) == 2


def test_job_status_changes_and_failed_retry_reuses_row(session_factory):
    record = _record("PLAAAAAAAAAA", [_video("video000001")])
    repository.persist_playlist(record)
    job = repository.create_or_reuse_job(record["id"])

    repository.update_job_status(job["id"], "processing")
    assert repository.get_job(job["id"])["status"] == "processing"

    repository.update_job_status(job["id"], "failed", "transcription failed")
    failed = repository.get_job(job["id"])
    assert failed["status"] == "failed"
    assert failed["error_message"] == "transcription failed"

    retry = repository.create_or_reuse_job(record["id"])
    assert retry == {"id": job["id"], "status": "pending"}
    assert repository.get_job(job["id"])["error_message"] is None

    repository.update_job_status(job["id"], "done")
    done = repository.get_job(job["id"])
    assert done["status"] == "done"
    assert done["error_message"] is None


def test_job_rejects_unknown_status(session_factory):
    record = _record("PLAAAAAAAAAA", [_video("video000001")])
    repository.persist_playlist(record)
    job = repository.create_or_reuse_job(record["id"])

    with pytest.raises(ValueError, match="Unsupported job status"):
        repository.update_job_status(job["id"], "cancelled")
