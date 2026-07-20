export default function LiveTranscript({ transcript }) {
  if (!transcript) {
    return (
      <div className="live-transcript live-transcript--empty">
        No transcript available yet. Upload call audio to generate one.
      </div>
    );
  }

  const confidencePercent = Math.round((transcript.stt_confidence ?? 0) * 100);

  return (
    <div className="live-transcript">
      <div className="live-transcript__header">
        <span className="live-transcript__title">Transcript</span>
        <span className="live-transcript__confidence">
          Transcription confidence: {confidencePercent}%
        </span>
      </div>
      <p className="live-transcript__text">{transcript.raw_text}</p>
    </div>
  );
}
