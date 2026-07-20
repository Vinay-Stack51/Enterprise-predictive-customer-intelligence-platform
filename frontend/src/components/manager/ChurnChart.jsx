import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

const getRiskColor = (probability) => {
  if (probability >= 0.7) return "#d64545";
  if (probability >= 0.4) return "#e08a2e";
  return "#3fa96a";
};

/**
 * Ranks the top at-risk customers by predicted churn probability.
 */
export default function ChurnChart({ data, topN = 10 }) {
  const chartData = (data || [])
    .slice(0, topN)
    .map((row) => ({
      name: row.customer_name,
      probability: Math.round(row.churn_probability * 100),
    }));

  return (
    <div className="chart-card">
      <h3 className="chart-card__title">Top At-Risk Customers</h3>
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={chartData} layout="vertical" margin={{ left: 40 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e0e2e7" />
          <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
          <YAxis type="category" dataKey="name" tick={{ fontSize: 11 }} width={120} />
          <Tooltip formatter={(value) => [`${value}%`, "Churn risk"]} />
          <Bar dataKey="probability">
            {chartData.map((row) => (
              <Cell key={row.name} fill={getRiskColor(row.probability / 100)} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
