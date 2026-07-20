/**
 * Renders color-coded pills for emotion, intent, and (optionally)
 * severity/escalation predictions, so an agent can grasp the call's
 * state at a glance.
 */

const EMOTION_COLORS = {
  anger: "#d64545",
  frustration: "#e08a2e",
  sadness: "#5b7fbd",
  fear: "#8256a8",
  neutral: "#7a7a7a",
  satisfaction: "#3fa96a",
  joy: "#2fae7a",
};

const SEVERITY_COLORS = {
  low: "#3fa96a",
  medium: "#e0b02e",
  high: "#e08a2e",
  critical: "#d64545",
};

function Pill({ label, value, color }) {
  return (
    <div className="emotion-intent-badge__pill" style={{ borderColor: color }}>
      <span className="emotion-intent-badge__pill-label">{label}</span>
      <span className="emotion-intent-badge__pill-value" style={{ color }}>
        {value}
      </span>
    </div>
  );
}

export default function EmotionIntentBadge({ emotion, intent, severity, escalated }) {
  return (
    <div className="emotion-intent-badge">
      {emotion && (
        <Pill
          label="Emotion"
          value={`${emotion.label} (${Math.round(emotion.confidence * 100)}%)`}
          color={EMOTION_COLORS[emotion.label] || "#7a7a7a"}
        />
      )}
      {intent && (
        <Pill
          label="Intent"
          value={intent.label.replace(/_/g, " ")}
          color="#3a6ea5"
        />
      )}
      {severity && (
        <Pill label="Severity" value={severity.label} color={SEVERITY_COLORS[severity.label] || "#7a7a7a"} />
      )}
      {escalated && (
        <div className="emotion-intent-badge__escalation-flag">⚠ Escalation flagged</div>
      )}
    </div>
  );
}
