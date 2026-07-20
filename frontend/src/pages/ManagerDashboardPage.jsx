import { useEffect, useState } from "react";
import {
  getChurnSummary,
  getComplaintForecast,
  getComplaintTrend,
  getEscalationSummary,
  getSatisfactionSummary,
} from "../api/dashboardApi";
import LoadingSpinner from "../components/common/LoadingSpinner";
import ChurnChart from "../components/manager/ChurnChart";
import ComplaintTrendChart from "../components/manager/ComplaintTrendChart";
import EscalationHeatmap from "../components/manager/EscalationHeatmap";
import SatisfactionGauge from "../components/manager/SatisfactionGauge";

export default function ManagerDashboardPage() {
  const [complaintTrend, setComplaintTrend] = useState([]);
  const [complaintForecast, setComplaintForecast] = useState([]);
  const [escalationSummary, setEscalationSummary] = useState([]);
  const [satisfactionSummary, setSatisfactionSummary] = useState([]);
  const [churnSummary, setChurnSummary] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let isMounted = true;

    async function loadDashboard() {
      try {
        const [trend, forecast, escalations, satisfaction, churn] = await Promise.all([
          getComplaintTrend(30),
          getComplaintForecast(7).catch(() => []),
          getEscalationSummary(30),
          getSatisfactionSummary(30),
          getChurnSummary(10),
        ]);
        if (!isMounted) return;
        setComplaintTrend(trend);
        setComplaintForecast(forecast);
        setEscalationSummary(escalations);
        setSatisfactionSummary(satisfaction);
        setChurnSummary(churn);
      } catch {
        if (isMounted) setError("Failed to load dashboard data.");
      } finally {
        if (isMounted) setIsLoading(false);
      }
    }

    loadDashboard();
    return () => {
      isMounted = false;
    };
  }, []);

  if (isLoading) return <LoadingSpinner label="Loading dashboard..." />;
  if (error) return <div className="manager-dashboard-page__error">{error}</div>;

  return (
    <div className="manager-dashboard-page">
      <h1 className="manager-dashboard-page__title">Manager Dashboard</h1>
      <div className="manager-dashboard-page__grid">
        <ComplaintTrendChart history={complaintTrend} forecast={complaintForecast} />
        <SatisfactionGauge data={satisfactionSummary} />
        <EscalationHeatmap data={escalationSummary} />
        <ChurnChart data={churnSummary} />
      </div>
    </div>
  );
}
