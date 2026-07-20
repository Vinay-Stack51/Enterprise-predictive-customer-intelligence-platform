/**
 * Auth API — login, registration, current-user lookup.
 *
 * Login uses the OAuth2 password flow the backend expects
 * (`application/x-www-form-urlencoded` with `username`/`password`
 * fields), not JSON.
 */

import axiosClient from "./axiosClient";

export async function login(email, password) {
  const form = new URLSearchParams();
  form.append("username", email);
  form.append("password", password);

  const response = await axiosClient.post("/auth/login", form, {
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
  });
  return response.data;
}

export async function register({ email, password, fullName, role = "agent" }) {
  const response = await axiosClient.post("/auth/register", {
    email,
    password,
    full_name: fullName,
    role,
  });
  return response.data;
}

export async function fetchCurrentUser() {
  const response = await axiosClient.get("/auth/me");
  return response.data;
}

export async function refreshTokens(refreshToken) {
  const response = await axiosClient.post("/auth/refresh", {
    refresh_token: refreshToken,
  });
  return response.data;
}
