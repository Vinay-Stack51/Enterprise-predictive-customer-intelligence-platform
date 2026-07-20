/**
 * Central Axios client for all API calls.
 *
 * Tokens are held in module-level variables (not localStorage) to
 * reduce XSS exposure risk. `AuthContext` calls `setTokens`/`clearTokens`
 * to keep this module in sync with the authenticated session.
 *
 * A response interceptor automatically retries a request once with a
 * refreshed access token on a 401, then gives up and clears the session
 * if the refresh itself fails.
 */

import axios from "axios";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "/api/v1";

let accessToken = null;
let refreshToken = null;
let onSessionExpired = null;

export function setTokens({ access_token, refresh_token }) {
  accessToken = access_token;
  refreshToken = refresh_token;
}

export function clearTokens() {
  accessToken = null;
  refreshToken = null;
}

export function getAccessToken() {
  return accessToken;
}

export function setSessionExpiredHandler(handler) {
  onSessionExpired = handler;
}

const axiosClient = axios.create({
  baseURL: API_BASE_URL,
  headers: { "Content-Type": "application/json" },
});

axiosClient.interceptors.request.use((config) => {
  if (accessToken) {
    config.headers.Authorization = `Bearer ${accessToken}`;
  }
  return config;
});

let refreshPromise = null;

axiosClient.interceptors.response.use(
  (response) => response,
  async (error) => {
    const originalRequest = error.config;

    if (error.response?.status === 401 && !originalRequest._retry && refreshToken) {
      originalRequest._retry = true;

      try {
        if (!refreshPromise) {
          refreshPromise = axios
            .post(`${API_BASE_URL}/auth/refresh`, { refresh_token: refreshToken })
            .then((res) => {
              setTokens(res.data);
              return res.data;
            })
            .finally(() => {
              refreshPromise = null;
            });
        }
        const newTokens = await refreshPromise;
        originalRequest.headers.Authorization = `Bearer ${newTokens.access_token}`;
        return axiosClient(originalRequest);
      } catch (refreshError) {
        clearTokens();
        if (onSessionExpired) onSessionExpired();
        return Promise.reject(refreshError);
      }
    }

    return Promise.reject(error);
  }
);

export default axiosClient;
