import { useCallback, useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { getCallResponse, getLatestTranscript, processCallPipeline, transcribeCallAudio } from "../api/callApi";
import { listPredictionsForCall } from "../api/predictionApi";
import AgentAssistPanel from "../components/agent/AgentAssistPanel";
import LoadingSpinner from "../components/common/LoadingSpinner";

export default function CallDetailPage() {
  const { callId } = useParams();

  const [transcript, setTranscript] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [aiResponse, setAiResponse] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState(null);

  const loadCallData = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const [transcriptData, predictionsData] = await Promise.all([
        getLatestTranscript(callId).catch(() => null),
        listPredictionsForCall(callId).catch(() => []),
      ]);
      setTranscript(transcriptData);
      setPredictions(predictionsData);

      if (predictionsData.length > 0) {
        const response = await getCallResponse(callId).catch(() => null);
        setAiResponse(response);
      }
    } catch {
      setError("Failed to load call details.");
    } finally {
      setIsLoading(false);
    }
  }, [callId]);

  useEffect(() => {
    loadCallData();
  }, [loadCallData]);

  const handleUploadAudio = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setIsProcessing(true);
    setError(null);
    try {
      const transcriptData = await transcribeCallAudio(callId, file);
      setTranscript(transcriptData);
    } catch {
      setError("Transcription failed. Please try a different audio file.");
    } finally {
      setIsProcessing(false);
    }
  };

  const handleProcessPipeline = async () => {
    setIsProcessing(true);
    setError(null);
    try {
      await processCallPipeline(callId);
      await loadCallData();
    } catch {
      setError("Pipeline processing failed. Ensure a transcript exists first.");
    } finally {
      setIsProcessing(false);
    }
  };

  if (isLoading) return <LoadingSpinner label="Loading call details..." />;

  return (
    <div className="call-detail-page">
      <h1 className="call-detail-page__title">Call Details</h1>

      {error && <div className="call-detail-page__error">{error}</div>}

      <div className="call-detail-page__actions">
        <label className="call-detail-page__upload-btn">
          {isProcessing ? "Working..." : "Upload Call Audio"}
          <input
            type="file"
            accept="audio/*"
            onChange={handleUploadAudio}
            disabled={isProcessing}
            hidden
          />
        </label>
        <button
          className="call-detail-page__process-btn"
          onClick={handleProcessPipeline}
          disabled={isProcessing || !transcript}
        >
          {isProcessing ? "Processing..." : "Run AI Analysis"}
        </button>
      </div>

      <AgentAssistPanel transcript={transcript} predictions={predictions} aiResponse={aiResponse} />
    </div>
  );
}
