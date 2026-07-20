import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

/**
 * Shows the trend of average predicted CSAT over time, plus a large
 * "current value" readout using the most recent day with data.
 */
export default function SatisfactionGauge({ data }) {
  const chartData = (data || []).map((row) => ({
    date: row.date,
    score: row.avg_satisfaction_score,
  }));

  const latestWithScore = [...chartData].reverse().find((row) => row.score !== null);
  const currentScore = latestWithScore?.score ?? null;

  const scoreColor = currentScore === null ? "#7a7a7a" : currentScore >= 4 ? "#3fa96a" : currentScore >= 3 ? "#e0b02e" : "#d64545";

  return (
    <div className="chart-card">
      <h3 className="chart-card__title">Customer Satisfaction (CSAT)</h3>
      <div className="satisfaction-gauge__current" style={{ color: scoreColor }}>
        {currentScore !== null ? currentScore.toFixed(1) : "—"}
        <span className="satisfaction-gauge__current-scale"> / 5.0</span>
      </div>
      <ResponsiveContainer width="100%" height={200}>
        <AreaChart data={chartData}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e0e2e7" />
          <XAxis dataKey="date" tick={{ fontSize: 11 }} />
          <YAxis domain={[1, 5]} tick={{ fontSize: 11 }} />
          <Tooltip />
          <Area
            type="monotone"
            dataKey="score"
            stroke="#2f5fa8"
            fill="#2f5fa833"
            connectNulls
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
