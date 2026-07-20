/**
 * Call API — CRUD operations against `/calls`, plus transcription
 * upload and ML pipeline triggering.
 */

import axiosClient from "./axiosClient";

export async function listCalls({ skip = 0, limit = 100, customerId, agentId } = {}) {
  const response = await axiosClient.get("/calls", {
    params: { skip, limit, customer_id: customerId, agent_id: agentId },
  });
  return response.data;
}

export async function getCall(callId) {
  const response = await axiosClient.get(`/calls/${callId}`);
  return response.data;
}

export async function createCall({ customerId, agentId, channel }) {
  const response = await axiosClient.post("/calls", {
    customer_id: customerId,
    agent_id: agentId,
    channel,
  });
  return response.data;
}

export async function updateCall(callId, updates) {
  const response = await axiosClient.patch(`/calls/${callId}`, updates);
  return response.data;
}

export async function transcribeCallAudio(callId, audioFile) {
  const formData = new FormData();
  formData.append("audio_file", audioFile);

  const response = await axiosClient.post(`/calls/${callId}/transcribe`, formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return response.data;
}

export async function getLatestTranscript(callId) {
  const response = await axiosClient.get(`/calls/${callId}/transcripts/latest`);
  return response.data;
}

export async function processCallPipeline(callId) {
  const response = await axiosClient.post(`/calls/${callId}/process`);
  return response.data;
}

export async function getCallResponse(callId) {
  const response = await axiosClient.get(`/calls/${callId}/response`);
  return response.data;
}
