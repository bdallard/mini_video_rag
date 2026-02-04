"""Integration tests for storage factory."""

import pytest
from mini_videorag.storage.factory import StorageFactory


class TestStorageFactory:
    """Test storage factory with environment configurations."""

    def test_create_minio_storage_with_config(self, monkeypatch):
        """Test creating MinIO storage from environment."""
        monkeypatch.setenv("STORAGE_TYPE", "minio")
        monkeypatch.setenv("STORAGE_ENDPOINT_URL", "http://localhost:9000")
        monkeypatch.setenv("STORAGE_BUCKET_NAME", "test-bucket")

        storage = StorageFactory.from_env()
        assert storage is not None
        assert storage.bucket_name == "test-bucket"

    def test_create_s3_storage_with_config(self, monkeypatch):
        """Test creating S3 storage from environment."""
        monkeypatch.setenv("STORAGE_TYPE", "s3")
        monkeypatch.setenv("STORAGE_BUCKET_NAME", "production-bucket")

        storage = StorageFactory.from_env()
        assert storage is not None
        assert storage.bucket_name == "production-bucket"
