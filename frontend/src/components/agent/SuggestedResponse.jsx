import { useState } from "react";

export default function SuggestedResponse({ response }) {
  const [copied, setCopied] = useState(false);

  if (!response) {
    return (
      <div className="suggested-response suggested-response--empty">
        No suggested response yet. Process the call to generate one.
      </div>
    );
  }

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(response.response_text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard access can fail (e.g. insecure context); fail silently,
      // the agent can still select and copy the text manually.
    }
  };

  return (
    <div className="suggested-response">
      <div className="suggested-response__header">
        <span className="suggested-response__title">Suggested Response</span>
        <span className="suggested-response__tone">Tone: {response.tone}</span>
      </div>
      <p className="suggested-response__text">{response.response_text}</p>
      <button className="suggested-response__copy-btn" onClick={handleCopy}>
        {copied ? "Copied!" : "Copy to clipboard"}
      </button>
    </div>
  );
}
