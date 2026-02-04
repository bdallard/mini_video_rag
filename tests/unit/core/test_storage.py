"""Tests for core storage classes."""

import pytest
from pathlib import Path


class TestBaseObjectStorage:
    """Test BaseObjectStorage edge cases."""

    def test_convenience_methods(self):
        """Test upload_from_path and download_to_path convenience methods."""
        from mini_videorag.core.storage import BaseObjectStorage, StorageObject
        from typing import BinaryIO, List, Optional, Dict
        import tempfile
        import os

        class MockStorage(BaseObjectStorage):
            def __init__(self):
                self.uploaded_data = {}

            def upload(
                self,
                file: BinaryIO,
                key: str,
                metadata: Optional[Dict[str, str]] = None,
                content_type: Optional[str] = None,
            ) -> str:
                self.uploaded_data[key] = file.read()
                return key

            def download(self, key: str, file: BinaryIO) -> None:
                file.write(self.uploaded_data.get(key, b""))

            def delete(self, key: str) -> bool:
                return key in self.uploaded_data

            def exists(self, key: str) -> bool:
                return key in self.uploaded_data

            def list(self, prefix: str = "") -> List[StorageObject]:
                return []

            def get_url(self, key: str, expires_in: int = 3600) -> str:
                return f"https://storage/{key}"

        storage = MockStorage()

        # Test upload_from_path
        with tempfile.NamedTemporaryFile(mode="wb", delete=False) as f:
            f.write(b"test data")
            temp_path = f.name

        try:
            key = storage.upload_from_path(temp_path, "test_key")
            assert key == "test_key"
            assert storage.exists("test_key")
        finally:
            os.unlink(temp_path)

        # Test download_to_path
        with tempfile.NamedTemporaryFile(mode="wb", delete=False) as f:
            download_path = f.name

        try:
            storage.download_to_path("test_key", download_path)
            with open(download_path, "rb") as f:
                assert f.read() == b"test data"
        finally:
            os.unlink(download_path)

    def test_abstract_methods_required(self):
        """Test that abstract methods must be implemented."""
        from mini_videorag.core.storage import BaseObjectStorage

        # This should raise TypeError when trying to instantiate
        # without implementing abstract methods
        with pytest.raises(TypeError):
            BaseObjectStorage()
