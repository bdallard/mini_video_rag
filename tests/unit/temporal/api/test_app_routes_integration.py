"""Integration tests for FastAPI app with routers."""

import pytest
from mini_videorag.temporal.api.app import create_app


@pytest.mark.unit
class TestAppIntegration:
    """Test FastAPI app integration with routers."""

    def test_app_creation_with_no_routes(self):
        """Test app creation with empty routes list."""
        app = create_app([])
        assert app is not None
        assert app.title == "Video RAG API"

    def test_app_has_system_routes(self):
        """Test that system routes are registered."""
        app = create_app([])

        paths = [route.path for route in app.routes]

        assert "/" in paths
        assert "/health" in paths

    def test_app_has_workflow_routes(self):
        """Test that workflow routes are registered."""
        app = create_app([])

        paths = [route.path for route in app.routes]

        assert "/workflows/analyze" in paths
        assert "/workflows/{workflow_id}/progress" in paths
        assert "/workflows/{workflow_id}/result" in paths

    def test_app_has_storage_routes(self):
        """Test that storage routes are registered."""
        app = create_app([])

        paths = [route.path for route in app.routes]

        assert "/storage/upload" in paths
        assert "/storage/objects" in paths
        assert "/storage/url/{key:path}" in paths

    def test_app_docs_enabled(self):
        """Test that API documentation is enabled."""
        app = create_app([])

        paths = [route.path for route in app.routes]

        assert "/docs" in paths or "/openapi.json" in paths
        assert "/openapi.json" in paths
