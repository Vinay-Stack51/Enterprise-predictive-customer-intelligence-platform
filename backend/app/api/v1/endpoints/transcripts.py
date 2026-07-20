"""
Transcript endpoints: upload call audio for transcription, and retrieve
transcripts for a call.
"""

from uuid import UUID

from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.constants import UserRole
from app.db.session import get_db
from app.schemas.transcript import TranscriptRead
from app.services.transcript_service import TranscriptService

router = APIRouter(prefix="/calls", tags=["transcripts"])


@router.post(
    "/{call_id}/transcribe",
    response_model=TranscriptRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles(UserRole.ADMIN, UserRole.MANAGER, UserRole.AGENT))],
)
async def transcribe_call_audio(
    call_id: UUID,
    audio_file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> TranscriptRead:
    """
    Upload an audio recording for a call and run speech-to-text
    transcription on it, persisting the result as a Transcript row.
    """
    content = await audio_file.read()
    service = TranscriptService(db)
    transcript = service.transcribe_call(call_id, audio_file.filename or "audio.wav", content)
    return TranscriptRead.model_validate(transcript)


@router.get(
    "/{call_id}/transcripts",
    response_model=list[TranscriptRead],
    dependencies=[Depends(get_current_user)],
)
def list_call_transcripts(call_id: UUID, db: Session = Depends(get_db)) -> list[TranscriptRead]:
    """List all transcripts recorded for a call (supports retry history)."""
    service = TranscriptService(db)
    return [TranscriptRead.model_validate(t) for t in service.list_transcripts(call_id)]


@router.get(
    "/{call_id}/transcripts/latest",
    response_model=TranscriptRead,
    dependencies=[Depends(get_current_user)],
)
def get_latest_call_transcript(call_id: UUID, db: Session = Depends(get_db)) -> TranscriptRead:
    """Retrieve the most recent transcript for a call."""
    service = TranscriptService(db)
    return TranscriptRead.model_validate(service.get_latest_transcript(call_id))
