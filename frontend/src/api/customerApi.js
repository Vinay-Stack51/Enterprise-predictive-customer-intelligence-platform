/**
 * Customer API — CRUD operations against `/customers`.
 */

import axiosClient from "./axiosClient";

export async function listCustomers({ skip = 0, limit = 100 } = {}) {
  const response = await axiosClient.get("/customers", { params: { skip, limit } });
  return response.data;
}

export async function getCustomer(customerId) {
  const response = await axiosClient.get(`/customers/${customerId}`);
  return response.data;
}

export async function createCustomer(customerData) {
  const response = await axiosClient.post("/customers", customerData);
  return response.data;
}

export async function updateCustomer(customerId, updates) {
  const response = await axiosClient.patch(`/customers/${customerId}`, updates);
  return response.data;
}

export async function deleteCustomer(customerId) {
  await axiosClient.delete(`/customers/${customerId}`);
}
