/**
 * Dashboard API — manager-level analytics and agent performance summaries.
 */

import axiosClient from "./axiosClient";

export async function getComplaintTrend(days = 30) {
  const response = await axiosClient.get("/dashboard/manager/complaint-trend", {
    params: { days },
  });
  return response.data;
}

export async function getEscalationSummary(days = 30) {
  const response = await axiosClient.get("/dashboard/manager/escalation-summary", {
    params: { days },
  });
  return response.data;
}

export async function getSatisfactionSummary(days = 30) {
  const response = await axiosClient.get("/dashboard/manager/satisfaction-summary", {
    params: { days },
  });
  return response.data;
}

export async function getChurnSummary(limit = 100) {
  const response = await axiosClient.get("/dashboard/manager/churn-summary", {
    params: { limit },
  });
  return response.data;
}

export async function getComplaintForecast(forecastDays = 7) {
  const response = await axiosClient.get("/dashboard/manager/complaint-forecast", {
    params: { forecast_days: forecastDays },
  });
  return response.data;
}

export async function getAgentPerformance(agentId) {
  const response = await axiosClient.get(`/dashboard/agent/${agentId}/performance`);
  return response.data;
}

export async function getEnterpriseDashboard(params = {}) {
  const response = await axiosClient.get("/intelligence/dashboard", { params });
  return response.data;
}

export async function getCustomerSegmentation() {
  const response = await axiosClient.get("/intelligence/segmentation");
  return response.data;
}

export async function getChurnRiskDetails(params = {}) {
  const response = await axiosClient.get("/intelligence/churn", { params });
  return response.data;
}

export async function getBusinessInsights(days = 60) {
  const response = await axiosClient.get("/intelligence/insights", { params: { days } });
  return response.data;
}

export async function analyzeConversationText(payload) {
  const response = await axiosClient.post("/intelligence/conversations/analyze", payload);
  return response.data;
}

export async function getSystemStatus() {
  const response = await axiosClient.get("/intelligence/system-status");
  return response.data;
}

export async function loadDemoDataset() {
  const response = await axiosClient.post("/intelligence/demo/load");
  return response.data;
}

export async function clearDemoDataset() {
  const response = await axiosClient.delete("/intelligence/demo/clear");
  return response.data;
}
