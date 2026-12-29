"""
Transcript service: handles validated audio upload persistence,
Whisper speech-to-text transcription, and direct text transcript
submission for a Call.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import MLInferenceError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.ml.speech_to_text.infer import speech_to_text_model
from app.models.transcript import Transcript
from app.repositories.call_repository import CallRepository
from app.repositories.transcript_repository import TranscriptRepository

logger = get_logger(__name__)


class TranscriptService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.call_repo = CallRepository(db)
        self.transcript_repo = TranscriptRepository(db)

    def _validate_audio_upload(self, filename: str, content: bytes) -> str:
        """Validate filename extension, non-empty payload, and size limit."""
        if not content or len(content) == 0:
            raise ValidationError(detail="Uploaded audio file is empty")

        max_bytes = settings.MAX_AUDIO_UPLOAD_MB * 1024 * 1024
        if len(content) > max_bytes:
            raise ValidationError(
                detail=f"Audio file exceeds maximum allowed size of {settings.MAX_AUDIO_UPLOAD_MB} MB"
            )

        # Strip directory components to prevent path traversal
        safe_name = Path(filename or "audio.wav").name
        suffix = Path(safe_name).suffix.lower()
        allowed = {ext.lower() for ext in settings.ALLOWED_AUDIO_EXTENSIONS}
        if suffix not in allowed:
            raise ValidationError(
                detail=f"Unsupported audio format '{suffix or 'unknown'}'. "
                f"Allowed formats: {', '.join(sorted(allowed))}"
            )

        # Lightweight container header validation for WAV files
        if suffix == ".wav" and (len(content) < 12 or content[:4] != b"RIFF" or content[8:12] != b"WAVE"):
            raise ValidationError(detail="Invalid WAV audio file header")

        return suffix

    def _persist_audio(self, call_id: UUID, suffix: str, content: bytes) -> Path:
        upload_dir = Path(settings.AUDIO_UPLOAD_DIR)
        upload_dir.mkdir(parents=True, exist_ok=True)
        target_path = (upload_dir / f"{call_id}_{uuid.uuid4().hex}{suffix}").resolve()
        if upload_dir.resolve() not in target_path.parents:
            raise ValidationError(detail="Invalid upload destination path")
        target_path.write_bytes(content)
        return target_path

    def transcribe_call(self, call_id: UUID, filename: str, content: bytes) -> Transcript:
        """
        Validate and persist an uploaded audio file for a call, run Whisper
        STT inference on it, and store the resulting transcript.
        """
        call = self.call_repo.get(call_id)
        if call is None:
            raise NotFoundError(detail="Call not found")

        suffix = self._validate_audio_upload(filename, content)
        audio_path = self._persist_audio(call_id, suffix, content)

        try:
            result = speech_to_text_model.predict(str(audio_path))
        except Exception as exc:  # noqa: BLE001
            # Clean up invalid/unprocessed audio file on failure
            logger.error(
                "Speech-to-text inference failed",
                extra={"call_id": str(call_id), "error": str(exc)},
            )
            raise MLInferenceError(
                detail=(
                    "Speech-to-text transcription failed. Ensure Whisper model access or "
                    "OPENAI_API_KEY is configured, and that ffmpeg is installed for non-WAV "
                    f"audio formats. Details: {type(exc).__name__}"
                )
            ) from exc

        text = (result.get("text") or "").strip()
        if not text:
            raise MLInferenceError(
                detail="Transcription completed but produced empty text. Check that the audio contains clear speech."
            )

        self.call_repo.update(call, {"audio_file_path": str(audio_path)})

        transcript = self.transcript_repo.create(
            {
                "call_id": call_id,
                "raw_text": text,
                "language": result.get("language", "english"),
                "stt_confidence": result.get("confidence"),
                "stt_model_version": result.get("model_version"),
            }
        )
        logger.info(
            "Transcribed call",
            extra={"call_id": str(call_id), "transcript_id": str(transcript.id)},
        )
        return transcript

    def create_text_transcript(
        self, call_id: UUID, raw_text: str, language: str = "english"
    ) -> Transcript:
        """Persist a manually entered or pre-transcribed conversation transcript."""
        call = self.call_repo.get(call_id)
        if call is None:
            raise NotFoundError(detail="Call not found")

        cleaned = (raw_text or "").strip()
        if len(cleaned) < 5:
            raise ValidationError(detail="Transcript text must be at least 5 characters long")

        transcript = self.transcript_repo.create(
            {
                "call_id": call_id,
                "raw_text": cleaned,
                "language": language,
                "stt_confidence": 1.0,
                "stt_model_version": "manual_transcript",
            }
        )
        return transcript

    def get_latest_transcript(self, call_id: UUID) -> Transcript:
        transcript = self.transcript_repo.get_latest_by_call(call_id)
        if transcript is None:
            raise NotFoundError(detail="No transcript found for this call")
        return transcript

    def list_transcripts(self, call_id: UUID) -> list[Transcript]:
        return self.transcript_repo.get_by_call(call_id)
