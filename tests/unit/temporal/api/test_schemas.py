"""Tests for API schemas."""

import pytest
from pydantic import ValidationError

from mini_videorag.temporal.api.schemas.workflows import (
    StartWorkflowRequest,
    StartWorkflowResponse,
    WorkflowProgressResponse,
    WorkflowResultResponse,
)
from mini_videorag.temporal.api.schemas.system import (
    HealthResponse,
    ActivityInfo,
    ActivityListResponse,
)
from mini_videorag.temporal.api.schemas.storage import (
    StorageObjectResponse,
    StorageListResponse,
    StorageUrlResponse,
)


@pytest.mark.unit
class TestWorkflowSchemas:
    """Test workflow-related schemas."""

    def test_start_workflow_request_valid(self):
        """Test valid StartWorkflowRequest."""
        request = StartWorkflowRequest(
            video_path="s3://bucket/video.mp4",
            video_id="video_123",
            processor_kwargs={"num_frames": 10},
        )
        assert request.video_path == "s3://bucket/video.mp4"
        assert request.video_id == "video_123"
        assert request.processor_kwargs == {"num_frames": 10}

    def test_start_workflow_request_defaults(self):
        """Test StartWorkflowRequest with defaults."""
        request = StartWorkflowRequest(video_path="s3://bucket/video.mp4", video_id="video_123")
        assert request.processor_kwargs == {}

    def test_workflow_progress_response_valid(self):
        """Test valid WorkflowProgressResponse."""
        response = WorkflowProgressResponse(
            workflow_id="wf_123",
            status="running",
            total_processors=5,
            completed_processors=2,
            current_processor="ocr",
            progress_pct=40.0,
            completed_processor_names=["transcription", "frame_extraction"],
        )
        assert response.workflow_id == "wf_123"
        assert response.status == "running"
        assert response.progress_pct == 40.0


@pytest.mark.unit
class TestSystemSchemas:
    """Test system-related schemas."""

    def test_health_response_valid(self):
        """Test valid HealthResponse."""
        response = HealthResponse(status="healthy")
        assert response.status == "healthy"


@pytest.mark.unit
class TestStorageSchemas:
    """Test storage-related schemas."""

    def test_storage_object_response_valid(self):
        """Test valid StorageObjectResponse."""
        obj = StorageObjectResponse(
            key="videos/test.mp4",
            size=1024,
            last_modified="2025-01-01T00:00:00Z",
            content_type="video/mp4",
        )
        assert obj.key == "videos/test.mp4"
        assert obj.size == 1024

    def test_storage_url_response_valid(self):
        """Test valid StorageUrlResponse."""
        response = StorageUrlResponse(
            key="videos/test.mp4", url="https://example.com/video.mp4", expires_in=3600
        )
        assert response.key == "videos/test.mp4"
        assert response.expires_in == 3600
