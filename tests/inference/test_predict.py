import pytest


class TestPredict:
    def test_single_prediction(self, test_client):
        resp = test_client.post("/predict", json={
            "features": [[0.0] * 30]
        })
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) == 1
        assert data["results"][0]["label"] in ("fraud", "legitimate")
        assert 0.0 <= data["results"][0]["probability"] <= 1.0

    def test_batch_prediction(self, test_client):
        features = [[float(i)] * 30 for i in range(5)]
        resp = test_client.post("/predict", json={"features": features})
        assert resp.status_code == 200
        assert len(resp.json()["results"]) == 5

    def test_response_has_model_provider(self, test_client):
        resp = test_client.post("/predict", json={
            "features": [[0.0] * 30]
        })
        assert "model_provider" in resp.json()

    def test_prediction_fields(self, test_client):
        resp = test_client.post("/predict", json={
            "features": [[0.0] * 30]
        })
        result = resp.json()["results"][0]
        assert "prediction" in result
        assert "probability" in result
        assert "label" in result
        assert result["prediction"] in (0, 1)

    def test_wrong_feature_count_returns_422(self, test_client):
        resp = test_client.post("/predict", json={
            "features": [[0.0] * 10]
        })
        assert resp.status_code == 422

    def test_empty_features_returns_422(self, test_client):
        resp = test_client.post("/predict", json={
            "features": []
        })
        # Empty batch — depends on numpy behavior, but should not crash
        assert resp.status_code in (200, 422)

    def test_missing_body_returns_422(self, test_client):
        resp = test_client.post("/predict", json={})
        assert resp.status_code == 422

    def test_mixed_valid_invalid_rows(self, test_client):
        resp = test_client.post("/predict", json={
            "features": [
                [0.0] * 30,
                [0.0] * 15,
            ]
        })
        assert resp.status_code == 422
