import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

/**
 * Renders historical daily complaint counts alongside a forward-looking
 * forecast (dashed line continues from the last historical point).
 */
export default function ComplaintTrendChart({ history, forecast }) {
  const historyData = (history || []).map((row) => ({
    date: row.date,
    actual: row.complaint_count,
  }));
  const forecastData = (forecast || []).map((row) => ({
    date: row.date,
    forecast: row.predicted_count,
  }));

  // Bridge the two series so the forecast line visually connects to history.
  const bridgedForecast =
    historyData.length > 0
      ? [{ date: historyData[historyData.length - 1].date, forecast: historyData[historyData.length - 1].actual }, ...forecastData]
      : forecastData;

  const merged = [...historyData];
  bridgedForecast.forEach((row) => {
    const existing = merged.find((r) => r.date === row.date);
    if (existing) {
      existing.forecast = row.forecast;
    } else {
      merged.push(row);
    }
  });

  return (
    <div className="chart-card">
      <h3 className="chart-card__title">Complaint Volume Trend & Forecast</h3>
      <ResponsiveContainer width="100%" height={280}>
        <LineChart data={merged}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e0e2e7" />
          <XAxis dataKey="date" tick={{ fontSize: 11 }} />
          <YAxis tick={{ fontSize: 11 }} />
          <Tooltip />
          <Legend />
          <Line
            type="monotone"
            dataKey="actual"
            name="Actual"
            stroke="#2f5fa8"
            strokeWidth={2}
            dot={false}
          />
          <Line
            type="monotone"
            dataKey="forecast"
            name="Forecast"
            stroke="#e08a2e"
            strokeWidth={2}
            strokeDasharray="5 4"
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
