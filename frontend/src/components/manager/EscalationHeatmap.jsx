import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

const getBarColor = (count) => {
  if (count === 0) return "#dff5e6";
  if (count <= 2) return "#ffe1a8";
  if (count <= 5) return "#f5a15a";
  return "#d64545";
};

/**
 * Renders daily escalation counts as a color-intensity bar chart —
 * effectively a 1D heatmap over time, avoiding a calendar-grid
 * dependency while still conveying "hot" days at a glance.
 */
export default function EscalationHeatmap({ data }) {
  const chartData = (data || []).map((row) => ({
    date: row.date,
    escalations: row.escalation_count,
  }));

  return (
    <div className="chart-card">
      <h3 className="chart-card__title">Daily Escalations</h3>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={chartData}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e0e2e7" />
          <XAxis dataKey="date" tick={{ fontSize: 11 }} />
          <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
          <Tooltip />
          <Bar dataKey="escalations">
            {chartData.map((row) => (
              <Cell key={row.date} fill={getBarColor(row.escalations)} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
