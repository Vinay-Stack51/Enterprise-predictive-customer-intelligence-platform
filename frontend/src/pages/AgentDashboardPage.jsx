import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { listCalls } from "../api/callApi";
import LoadingSpinner from "../components/common/LoadingSpinner";

const STATUS_LABELS = {
  in_progress: "In Progress",
  completed: "Completed",
  failed: "Failed",
  escalated: "Escalated",
};

export default function AgentDashboardPage() {
  const [calls, setCalls] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);
  const navigate = useNavigate();

  useEffect(() => {
    let isMounted = true;

    async function loadCalls() {
      try {
        const data = await listCalls({ limit: 50 });
        if (isMounted) setCalls(data);
      } catch {
        if (isMounted) setError("Failed to load calls. Please try again.");
      } finally {
        if (isMounted) setIsLoading(false);
      }
    }

    loadCalls();
    return () => {
      isMounted = false;
    };
  }, []);

  if (isLoading) return <LoadingSpinner label="Loading your calls..." />;
  if (error) return <div className="agent-dashboard-page__error">{error}</div>;

  return (
    <div className="agent-dashboard-page">
      <h1 className="agent-dashboard-page__title">Your Calls</h1>

      {calls.length === 0 ? (
        <p className="agent-dashboard-page__empty">No calls yet.</p>
      ) : (
        <table className="agent-dashboard-page__table">
          <thead>
            <tr>
              <th>Channel</th>
              <th>Status</th>
              <th>Duration</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {calls.map((call) => (
              <tr key={call.id}>
                <td>{call.channel}</td>
                <td>
                  <span className={`status-badge status-badge--${call.status}`}>
                    {STATUS_LABELS[call.status] || call.status}
                  </span>
                </td>
                <td>{call.duration_seconds ? `${call.duration_seconds}s` : "—"}</td>
                <td>
                  <button
                    className="agent-dashboard-page__view-btn"
                    onClick={() => navigate(`/agent/calls/${call.id}`)}
                  >
                    View
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
