"""Tests for call CRUD endpoints, run against a real Postgres test database."""

import uuid


class TestCreateCall:
    def test_create_call_succeeds(self, client, agent_user, auth_headers, sample_customer):
        user, _agent = agent_user
        response = client.post(
            "/api/v1/calls",
            json={"customer_id": str(sample_customer.id), "channel": "phone"},
            headers=auth_headers(user),
        )
        assert response.status_code == 201
        data = response.json()
        assert data["customer_id"] == str(sample_customer.id)
        assert data["status"] == "in_progress"
        assert data["channel"] == "phone"

    def test_create_call_with_agent_assigned(self, client, agent_user, auth_headers, sample_customer):
        user, agent = agent_user
        response = client.post(
            "/api/v1/calls",
            json={
                "customer_id": str(sample_customer.id),
                "agent_id": str(agent.id),
                "channel": "voip",
            },
            headers=auth_headers(user),
        )
        assert response.status_code == 201
        assert response.json()["agent_id"] == str(agent.id)

    def test_create_call_with_nonexistent_customer_returns_404(self, client, agent_user, auth_headers):
        user, _agent = agent_user
        response = client.post(
            "/api/v1/calls",
            json={"customer_id": str(uuid.uuid4()), "channel": "phone"},
            headers=auth_headers(user),
        )
        assert response.status_code == 404

    def test_create_call_requires_auth(self, client, sample_customer):
        response = client.post(
            "/api/v1/calls",
            json={"customer_id": str(sample_customer.id), "channel": "phone"},
        )
        assert response.status_code == 401


class TestGetCall:
    def test_get_existing_call(self, client, agent_user, auth_headers, sample_customer):
        user, _agent = agent_user
        create_response = client.post(
            "/api/v1/calls",
            json={"customer_id": str(sample_customer.id), "channel": "phone"},
            headers=auth_headers(user),
        )
        call_id = create_response.json()["id"]

        response = client.get(f"/api/v1/calls/{call_id}", headers=auth_headers(user))
        assert response.status_code == 200
        assert response.json()["id"] == call_id

    def test_get_nonexistent_call_returns_404(self, client, agent_user, auth_headers):
        user, _agent = agent_user
        response = client.get(f"/api/v1/calls/{uuid.uuid4()}", headers=auth_headers(user))
        assert response.status_code == 404


class TestListCalls:
    def test_list_calls_filters_by_customer(self, client, agent_user, auth_headers, sample_customer):
        user, _agent = agent_user
        client.post(
            "/api/v1/calls",
            json={"customer_id": str(sample_customer.id), "channel": "phone"},
            headers=auth_headers(user),
        )

        response = client.get(
            "/api/v1/calls",
            params={"customer_id": str(sample_customer.id)},
            headers=auth_headers(user),
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        assert all(c["customer_id"] == str(sample_customer.id) for c in data)


class TestUpdateCall:
    def test_update_call_status(self, client, agent_user, auth_headers, sample_customer):
        user, _agent = agent_user
        create_response = client.post(
            "/api/v1/calls",
            json={"customer_id": str(sample_customer.id), "channel": "phone"},
            headers=auth_headers(user),
        )
        call_id = create_response.json()["id"]

        response = client.patch(
            f"/api/v1/calls/{call_id}",
            json={"status": "completed", "duration_seconds": 420},
            headers=auth_headers(user),
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["duration_seconds"] == 420


class TestDeleteCall:
    def test_delete_call_requires_manager_or_admin(self, client, agent_user, auth_headers, sample_customer):
        user, _agent = agent_user
        create_response = client.post(
            "/api/v1/calls",
            json={"customer_id": str(sample_customer.id), "channel": "phone"},
            headers=auth_headers(user),
        )
        call_id = create_response.json()["id"]

        response = client.delete(f"/api/v1/calls/{call_id}", headers=auth_headers(user))
        assert response.status_code == 403

    def test_delete_call_succeeds_for_admin(self, client, admin_user, auth_headers, agent_user, sample_customer):
        agent_owner, _agent = agent_user
        create_response = client.post(
            "/api/v1/calls",
            json={"customer_id": str(sample_customer.id), "channel": "phone"},
            headers=auth_headers(agent_owner),
        )
        call_id = create_response.json()["id"]

        response = client.delete(f"/api/v1/calls/{call_id}", headers=auth_headers(admin_user))
        assert response.status_code == 204
