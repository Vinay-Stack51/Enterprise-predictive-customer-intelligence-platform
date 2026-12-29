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

const rawBaseUrl = (import.meta.env.VITE_API_BASE_URL || "/api/v1").trim();
const API_BASE_URL = rawBaseUrl.replace(/\/+$/, "") || "/api/v1";

const AUTH_ENDPOINTS = ["/auth/login", "/auth/refresh", "/auth/register"];

let accessToken = null;
let refreshToken = null;
let onSessionExpired = null;

function isAuthEndpoint(url = "") {
  return AUTH_ENDPOINTS.some((endpoint) => url.includes(endpoint));
}

export function setTokens(tokens) {
  accessToken = tokens?.access_token ?? null;
  refreshToken = tokens?.refresh_token ?? null;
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
    config.headers = config.headers || {};
    config.headers.Authorization = `Bearer ${accessToken}`;
  }
  return config;
});

let refreshPromise = null;

axiosClient.interceptors.response.use(
  (response) => response,
  async (error) => {
    const originalRequest = error.config;

    if (
      error.response?.status === 401 &&
      originalRequest &&
      !originalRequest._retry &&
      !isAuthEndpoint(originalRequest.url) &&
      refreshToken
    ) {
      originalRequest._retry = true;

      try {
        if (!refreshPromise) {
          refreshPromise = axios
            .post(`${API_BASE_URL}/auth/refresh`, { refresh_token: refreshToken })
            .then((res) => {
              if (!res.data?.access_token) {
                throw new Error("Invalid token refresh response");
              }
              setTokens(res.data);
              return res.data;
            })
            .finally(() => {
              refreshPromise = null;
            });
        }
        const newTokens = await refreshPromise;
        originalRequest.headers = originalRequest.headers || {};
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
