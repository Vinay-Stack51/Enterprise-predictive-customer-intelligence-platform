"""Tests for customer CRUD endpoints, run against a real Postgres test database."""

import uuid


class TestCreateCustomer:
    def test_create_customer_succeeds(self, client, agent_user, auth_headers):
        user, _agent = agent_user
        response = client.post(
            "/api/v1/customers",
            json={
                "full_name": "Alice Johnson",
                "email": f"alice-{uuid.uuid4().hex[:8]}@example.com",
                "account_tier": "premium",
                "tenure_months": 12,
                "lifetime_value": 3200.5,
            },
            headers=auth_headers(user),
        )
        assert response.status_code == 201
        data = response.json()
        assert data["full_name"] == "Alice Johnson"
        assert data["account_tier"] == "premium"

    def test_create_customer_rejects_duplicate_email(self, client, agent_user, auth_headers):
        user, _agent = agent_user
        email = f"dupcust-{uuid.uuid4().hex[:8]}@example.com"
        payload = {"full_name": "Bob", "email": email}

        first = client.post("/api/v1/customers", json=payload, headers=auth_headers(user))
        assert first.status_code == 201

        second = client.post("/api/v1/customers", json=payload, headers=auth_headers(user))
        assert second.status_code == 409

    def test_create_customer_requires_auth(self, client):
        response = client.post(
            "/api/v1/customers", json={"full_name": "No Auth", "email": "noauth@example.com"}
        )
        assert response.status_code == 401


class TestGetCustomer:
    def test_get_existing_customer(self, client, agent_user, auth_headers, sample_customer):
        user, _agent = agent_user
        response = client.get(f"/api/v1/customers/{sample_customer.id}", headers=auth_headers(user))
        assert response.status_code == 200
        assert response.json()["email"] == sample_customer.email

    def test_get_nonexistent_customer_returns_404(self, client, agent_user, auth_headers):
        user, _agent = agent_user
        response = client.get(f"/api/v1/customers/{uuid.uuid4()}", headers=auth_headers(user))
        assert response.status_code == 404


class TestListCustomers:
    def test_list_customers_returns_array(self, client, agent_user, auth_headers, sample_customer):
        user, _agent = agent_user
        response = client.get("/api/v1/customers", headers=auth_headers(user))
        assert response.status_code == 200
        assert isinstance(response.json(), list)
        assert any(c["id"] == str(sample_customer.id) for c in response.json())


class TestUpdateCustomer:
    def test_update_customer_tier(self, client, agent_user, auth_headers, sample_customer):
        user, _agent = agent_user
        response = client.patch(
            f"/api/v1/customers/{sample_customer.id}",
            json={"account_tier": "enterprise"},
            headers=auth_headers(user),
        )
        assert response.status_code == 200
        assert response.json()["account_tier"] == "enterprise"


class TestDeleteCustomer:
    def test_delete_customer_requires_manager_or_admin(self, client, agent_user, auth_headers, sample_customer):
        user, _agent = agent_user
        response = client.delete(f"/api/v1/customers/{sample_customer.id}", headers=auth_headers(user))
        assert response.status_code == 403

    def test_delete_customer_succeeds_for_manager(self, client, manager_user, auth_headers, sample_customer):
        response = client.delete(
            f"/api/v1/customers/{sample_customer.id}", headers=auth_headers(manager_user)
        )
        assert response.status_code == 204

        get_response = client.get(
            f"/api/v1/customers/{sample_customer.id}", headers=auth_headers(manager_user)
        )
        assert get_response.status_code == 404
