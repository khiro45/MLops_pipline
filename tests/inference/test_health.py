class TestHealth:
    def test_health_returns_200(self, test_client):
        resp = test_client.get("/health")
        assert resp.status_code == 200

    def test_health_model_loaded(self, test_client):
        data = test_client.get("/health").json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True

    def test_health_contains_model_info(self, test_client):
        info = test_client.get("/health").json()["model_info"]
        assert info["input_name"] == "input"
        assert info["output_name"] == "output"
        assert len(info["providers_active"]) > 0

    def test_model_meta_endpoint(self, test_client):
        resp = test_client.get("/model/meta")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["inputs"]) > 0
        assert len(data["outputs"]) > 0
        assert data["inputs"][0]["name"] == "input"

    def test_model_meta_shows_input_shape(self, test_client):
        data = test_client.get("/model/meta").json()
        shape = data["inputs"][0]["shape"]
        assert shape[-1] == 30
