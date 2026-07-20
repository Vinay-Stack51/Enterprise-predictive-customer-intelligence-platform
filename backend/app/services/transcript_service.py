"""
Transcript service: handles audio upload persistence and orchestrates
speech-to-text inference to produce a Transcript record for a Call.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import MLInferenceError, NotFoundError
from app.core.logging import get_logger
from app.ml.speech_to_text.infer import speech_to_text_model
from app.models.transcript import Transcript
from app.repositories.call_repository import CallRepository
from app.repositories.transcript_repository import TranscriptRepository

logger = get_logger(__name__)

_AUDIO_UPLOAD_DIR = Path(settings.DATASETS_DIR).parent / "call_audio_uploads"


class TranscriptService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.call_repo = CallRepository(db)
        self.transcript_repo = TranscriptRepository(db)

    def _persist_audio(self, call_id: UUID, filename: str, content: bytes) -> Path:
        _AUDIO_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename).suffix or ".wav"
        target_path = _AUDIO_UPLOAD_DIR / f"{call_id}_{uuid.uuid4().hex}{suffix}"
        target_path.write_bytes(content)
        return target_path

    def transcribe_call(self, call_id: UUID, filename: str, content: bytes) -> Transcript:
        """
        Persist an uploaded audio file for a call, run STT inference on it,
        and store the resulting transcript.
        """
        call = self.call_repo.get(call_id)
        if call is None:
            raise NotFoundError(detail="Call not found")

        audio_path = self._persist_audio(call_id, filename, content)

        try:
            result = speech_to_text_model.predict(str(audio_path))
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Speech-to-text inference failed",
                extra={"call_id": str(call_id), "error": str(exc)},
            )
            raise MLInferenceError(detail="Speech-to-text transcription failed") from exc

        self.call_repo.update(call, {"audio_file_path": str(audio_path)})

        transcript = self.transcript_repo.create(
            {
                "call_id": call_id,
                "raw_text": result["text"],
                "language": result["language"],
                "stt_confidence": result["confidence"],
                "stt_model_version": result["model_version"],
            }
        )
        logger.info(
            "Transcribed call",
            extra={"call_id": str(call_id), "transcript_id": str(transcript.id)},
        )
        return transcript

    def get_latest_transcript(self, call_id: UUID) -> Transcript:
        transcript = self.transcript_repo.get_latest_by_call(call_id)
        if transcript is None:
            raise NotFoundError(detail="No transcript found for this call")
        return transcript

    def list_transcripts(self, call_id: UUID) -> list[Transcript]:
        return self.transcript_repo.get_by_call(call_id)
