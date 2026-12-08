"""Persistence helpers for structured playlist and video records."""
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .db import get_engine, get_session_factory
from .models import Base, Job, Playlist, Video


def initialize_database() -> None:
    """Create missing tables. Existing tables and rows are left unchanged."""
    Base.metadata.create_all(get_engine())


def _persist_playlist(record: dict, session: Session) -> None:
    youtube_playlist_id = record["id"]
    playlist = session.scalar(
        select(Playlist).where(Playlist.youtube_playlist_id == youtube_playlist_id)
    )
    canonical_url = f"https://www.youtube.com/playlist?list={youtube_playlist_id}"
    if playlist is None:
        playlist = Playlist(
            youtube_playlist_id=youtube_playlist_id,
            url=canonical_url,
            title=record["title"],
        )
        session.add(playlist)
        session.flush()
    else:
        playlist.url = canonical_url
        playlist.title = record["title"]

    linked_ids = {video.youtube_video_id for video in playlist.videos}
    for item in record["videos"]:
        youtube_video_id = item["video_id"]
        video = session.scalar(
            select(Video).where(Video.youtube_video_id == youtube_video_id)
        )
        if video is None:
            video = Video(
                youtube_video_id=youtube_video_id,
                title=item["title"],
                url=f"https://www.youtube.com/watch?v={youtube_video_id}",
            )
            session.add(video)
            session.flush()
        else:
            video.title = item["title"]
            video.url = f"https://www.youtube.com/watch?v={youtube_video_id}"
        if youtube_video_id not in linked_ids:
            playlist.videos.append(video)
            linked_ids.add(youtube_video_id)


def persist_playlist(record: dict, session_factory: sessionmaker | None = None) -> None:
    """Create or update a playlist and link its videos without duplicate rows."""
    youtube_playlist_id = record["id"]
    # The pre-feature sample collection is not a YouTube playlist.
    if youtube_playlist_id.startswith("existing-"):
        return
    factory = session_factory or get_session_factory()
    with factory.begin() as session:
        _persist_playlist(record, session)


def import_registry(records: list[dict] | None = None) -> None:
    """Copy real YouTube playlist records from the old JSON registry into PostgreSQL."""
    from . import playlists

    for record in records if records is not None else playlists.list_playlists():
        persist_playlist(record)


def create_or_reuse_job(youtube_playlist_id: str) -> dict:
    """Return the single job row for a playlist, resetting a failed job for retry."""
    factory = get_session_factory()
    with factory.begin() as session:
        playlist = session.scalar(
            select(Playlist).where(Playlist.youtube_playlist_id == youtube_playlist_id)
        )
        if playlist is None:
            raise KeyError(youtube_playlist_id)
        job = playlist.job
        if job is None:
            job = Job(playlist=playlist, status="pending")
            session.add(job)
            session.flush()
        elif job.status == "failed":
            job.status = "pending"
            job.error_message = None
        return {"id": job.id, "status": job.status}


def get_job(job_id: int) -> dict | None:
    with get_session_factory()() as session:
        job = session.get(Job, job_id)
        if job is None:
            return None
        return {
            "id": job.id,
            "playlist_id": job.playlist.youtube_playlist_id,
            "playlist_title": job.playlist.title,
            "status": job.status,
            "error_message": job.error_message,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
        }


def get_job_for_playlist(youtube_playlist_id: str) -> dict | None:
    with get_session_factory()() as session:
        playlist = session.scalar(
            select(Playlist).where(Playlist.youtube_playlist_id == youtube_playlist_id)
        )
        if playlist is None or playlist.job is None:
            return None
        job = playlist.job
        return {"id": job.id, "status": job.status}


def update_job_status(job_id: int, status: str, error_message: str | None = None) -> None:
    if status not in {"pending", "processing", "done", "failed"}:
        raise ValueError(f"Unsupported job status: {status}")
    with get_session_factory().begin() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise KeyError(job_id)
        job.status = status
        job.error_message = error_message


def recover_processing_jobs() -> None:
    """Move jobs left processing by a server crash back to pending for user-initiated resume."""
    with get_session_factory().begin() as session:
        for job in session.scalars(select(Job).where(Job.status == "processing")):
            job.status = "pending"
            job.error_message = None
