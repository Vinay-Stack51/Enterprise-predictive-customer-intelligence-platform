import EmotionIntentBadge from "./EmotionIntentBadge";
import LiveTranscript from "./LiveTranscript";
import SuggestedResponse from "./SuggestedResponse";

/**
 * Composes the full agent-assist view for a single call: transcript,
 * emotion/intent/severity badges, key predicted metrics (resolution
 * time, satisfaction, escalation), and the AI-suggested response.
 */
export default function AgentAssistPanel({ transcript, predictions, aiResponse }) {
  const emotion = predictions?.find((p) => p.prediction_type === "emotion")?.payload;
  const intent = predictions?.find((p) => p.prediction_type === "intent")?.payload;
  const severity = predictions?.find((p) => p.prediction_type === "severity")?.payload;
  const escalation = predictions?.find((p) => p.prediction_type === "escalation")?.payload;
  const resolutionTime = predictions?.find((p) => p.prediction_type === "resolution_time")?.payload;
  const satisfaction = predictions?.find((p) => p.prediction_type === "satisfaction")?.payload;

  const escalated = escalation?.label === "escalation_likely";

  return (
    <div className="agent-assist-panel">
      <LiveTranscript transcript={transcript} />

      <EmotionIntentBadge
        emotion={emotion}
        intent={intent}
        severity={severity}
        escalated={escalated}
      />

      <div className="agent-assist-panel__metrics">
        {resolutionTime && (
          <div className="agent-assist-panel__metric-card">
            <span className="agent-assist-panel__metric-label">Estimated Resolution Time</span>
            <span className="agent-assist-panel__metric-value">
              {resolutionTime.predicted_minutes} min
            </span>
          </div>
        )}
        {satisfaction && (
          <div className="agent-assist-panel__metric-card">
            <span className="agent-assist-panel__metric-label">Predicted Satisfaction</span>
            <span className="agent-assist-panel__metric-value">
              {satisfaction.predicted_score.toFixed(1)} / 5.0
            </span>
          </div>
        )}
        {escalation && (
          <div className="agent-assist-panel__metric-card">
            <span className="agent-assist-panel__metric-label">Escalation Risk</span>
            <span className="agent-assist-panel__metric-value">
              {Math.round(escalation.probability * 100)}%
            </span>
          </div>
        )}
      </div>

      <SuggestedResponse response={aiResponse} />
    </div>
  );
}
