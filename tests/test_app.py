import base64
import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from app import _verify_model_checksum, create_app


class StubModel:
    names = {0: "Door-Dent"}

    def predict(self, **_kwargs):
        return [type("Result", (), {"boxes": None})()]


class DetectionModel:
    names = {0: "Door-Dent"}

    def predict(self, **_kwargs):
        scalar = lambda value: type("Scalar", (), {"item": lambda self: value})()
        coordinates = type("Coordinates", (), {"tolist": lambda self: [1.8, 2.2, 10.9, 12.1]})()
        box = type("Box", (), {
            "cls": [scalar(0)],
            "conf": [scalar(0.87654)],
            "xyxy": [coordinates],
        })()
        return [type("Result", (), {"boxes": [box]})()]


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(model=StubModel()).test_client()

    @staticmethod
    def image_upload(filename="car.jpg", image_format="JPEG"):
        image_bytes = io.BytesIO()
        Image.new("RGB", (16, 16), color="white").save(image_bytes, format=image_format)
        image_bytes.seek(0)
        return image_bytes, filename

    def test_health_endpoints(self):
        self.assertEqual(self.client.get("/health/live").status_code, 200)
        self.assertEqual(self.client.get("/health/ready").status_code, 200)

    def test_basic_auth_protects_ui_and_inference_but_not_health(self):
        username = "vision-user"
        password = "long-test-password-2026"
        with patch.dict(os.environ, {"API_USERNAME": username, "API_PASSWORD": password}):
            client = create_app(model=StubModel()).test_client()

        self.assertEqual(client.get("/").status_code, 401)
        self.assertEqual(client.post("/api/v1/detect").status_code, 401)
        self.assertEqual(client.get("/health/live").status_code, 200)
        auth = base64.b64encode(
            "{}:{}".format(username, password).encode("utf-8")
        ).decode("ascii")
        self.assertEqual(
            client.get("/", headers={"Authorization": "Basic {}".format(auth)}).status_code,
            200,
        )

    def test_authentication_rejects_weak_password_configuration(self):
        with patch.dict(
            os.environ,
            {"API_USERNAME": "vision-user", "API_PASSWORD": "short"},
        ):
            with self.assertRaisesRegex(ValueError, "at least 16 characters"):
                create_app(model=StubModel())

    def test_model_checksum_verification_rejects_mismatch(self):
        contents = b"trusted test checkpoint"
        expected = hashlib.sha256(contents).hexdigest()
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "model.pt"
            checkpoint.write_bytes(contents)
            with patch.dict(os.environ, {"MODEL_SHA256": expected}):
                _verify_model_checksum(checkpoint)
            with patch.dict(os.environ, {"MODEL_SHA256": "0" * 64}):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    _verify_model_checksum(checkpoint)
            with patch.dict(os.environ, {"MODEL_SHA256": "not-a-digest"}):
                with self.assertRaisesRegex(ValueError, "64-character"):
                    _verify_model_checksum(checkpoint)

    def test_rejects_mismatched_file_extension(self):
        response = self.client.post(
            "/api/v1/detect",
            data={"file": self.image_upload(filename="car.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("does not match", response.get_json()["error"])

    def test_rejects_invalid_image_contents(self):
        response = self.client.post(
            "/api/v1/detect",
            data={"file": (io.BytesIO(b"not an image"), "car.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("valid supported image", response.get_json()["error"])

    def test_rejects_image_above_configured_upload_limit(self):
        self.client.application.extensions["max_image_bytes"] = 4
        response = self.client.post(
            "/api/v1/detect",
            data={"file": self.image_upload()},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("maximum upload size", response.get_json()["error"])

    def test_request_size_limit_uses_json_error_response(self):
        self.client.application.config["MAX_CONTENT_LENGTH"] = 100
        response = self.client.post(
            "/api/v1/detect",
            data={"file": self.image_upload()},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 413)
        self.assertIn("maximum upload size", response.get_json()["error"])

    def test_detect_returns_api_contract(self):
        response = self.client.post(
            "/api/v1/detect",
            data={"file": self.image_upload()},
            content_type="multipart/form-data",
        )
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(payload["success"])
        self.assertEqual(payload["detections"], [])
        self.assertTrue(payload["image_data"])

    def test_legacy_endpoint_remains_available(self):
        response = self.client.post(
            "/detect",
            data={"file": self.image_upload()},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)

    def test_detection_includes_label_confidence_and_pixel_box(self):
        client = create_app(model=DetectionModel()).test_client()
        response = client.post(
            "/api/v1/detect",
            data={"file": self.image_upload()},
            content_type="multipart/form-data",
        )
        detection = response.get_json()["detections"][0]
        self.assertEqual(response.status_code, 200)
        self.assertEqual(detection["class"], "Door-Dent")
        self.assertEqual(detection["class_id"], 0)
        self.assertEqual(detection["confidence"], 0.8765)
        self.assertEqual(detection["bbox"], [1, 2, 10, 12])


if __name__ == "__main__":
    unittest.main()
