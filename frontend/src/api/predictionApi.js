/**
 * Prediction API — read-only access to ML predictions for a call.
 */

import axiosClient from "./axiosClient";

export async function listPredictionsForCall(callId) {
  const response = await axiosClient.get(`/predictions/by-call/${callId}`);
  return response.data;
}

export async function getPredictionForCall(callId, predictionType) {
  const response = await axiosClient.get(`/predictions/by-call/${callId}/${predictionType}`);
  return response.data;
}

export async function listPredictionsByType(predictionType, { skip = 0, limit = 100 } = {}) {
  const response = await axiosClient.get(`/predictions/by-type/${predictionType}`, {
    params: { skip, limit },
  });
  return response.data;
}
