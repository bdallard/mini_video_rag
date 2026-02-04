"""
End-to-end test for Temporal Video Workflow API.

Tests the complete critical path through the Temporal workflow:
1. Upload video to storage (POST /storage/upload)
2. Start video analysis workflow (POST /workflows/analyze)
3. Monitor workflow progress (GET /workflows/{id}/progress)
4. Verify all processors completed successfully

Prerequisites:
- Temporal server running (docker-compose up temporal)
- API server running on http://0.0.0.0:8000
- Worker running to process workflows (python -m mini_videorag.temporal.run_worker)

Test video (change it if you want): tests/data/test_subtitle_person_foods.mp4

Expected duration: ~3 minutes for a 1:30min video with 9 processors on MacBook Pro M3 Pro 
"""

import time
import pytest
import requests
from pathlib import Path

API_BASE_URL = "http://0.0.0.0:8000"
MAX_WAIT_SECONDS = 300
POLL_INTERVAL = 5

EXPECTED_PROCESSORS = [
    "frame_extraction",
    "music_detection",
    "transcription",
    "brand_detection",
    "content_safety",
    "object_detection",
    "ocr",
    "person_detection",
    "subtitle_check",
]


@pytest.fixture
def api_client():
    """Create a session for API requests with retries."""
    session = requests.Session()
    # Configure retries for transient failures
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    return session


@pytest.fixture
def check_api_available(api_client):
    """Check if API server is running."""
    try:
        response = api_client.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code != 200:
            pytest.skip(f"API server not healthy at {API_BASE_URL}")
    except requests.exceptions.RequestException as e:
        pytest.skip(f"API server not available at {API_BASE_URL}: {e}")


@pytest.fixture
def unique_video_id():
    """Generate a unique video ID for each test."""
    import uuid

    return f"test_{uuid.uuid4().hex[:8]}"


@pytest.mark.slow
class TestTemporalWorkflowAPI:
    """End-to-end test for Temporal workflow via REST API - complete critical path only."""

    def test_complete_workflow_with_storage_upload(
        self, real_test_video_path, api_client, check_api_available, unique_video_id
    ):
        """
        Test the complete end-to-end workflow through all stages.

        This is the primary E2E test that validates the entire system:
        - Stage 1: Upload video file to storage backend
        - Stage 2: Start Temporal workflow for video analysis
        - Stage 3: Monitor workflow progress with polling
        - Stage 4: Verify all expected processors completed successfully

        This test covers the critical happy path and takes ~5 minutes to complete.
        """

        # Step 1: Upload video to storage
        print(f"\n📤 Step 1: Uploading video file...")
        video_key = f"{unique_video_id}.mp4"

        with open(real_test_video_path, "rb") as video_file:
            files = {"file": (Path(real_test_video_path).name, video_file, "video/mp4")}
            data = {"key": video_key}

            upload_response = api_client.post(
                f"{API_BASE_URL}/storage/upload", files=files, data=data, timeout=60
            )

        # Verify upload response
        assert upload_response.status_code == 200, f"Upload failed: {upload_response.text}"
        upload_data = upload_response.json()

        assert "s3_path" in upload_data
        assert "key" in upload_data
        assert upload_data["key"] == video_key
        assert upload_data["s3_path"].startswith("s3://")

        s3_path = upload_data["s3_path"]
        print(f"✓ Video uploaded: {s3_path}")
        print(f"  Size: {upload_data.get('size', 'N/A')} bytes")

        # Step 2: Start workflow
        print(f"\n🚀 Step 2: Starting video analysis workflow...")
        workflow_payload = {
            "video_path": s3_path,
            "video_id": unique_video_id,
            "processor_kwargs": {"num_frames": 5},
        }

        workflow_response = api_client.post(
            f"{API_BASE_URL}/workflows/analyze", json=workflow_payload, timeout=30
        )

        # Verify workflow started
        assert (
            workflow_response.status_code == 200
        ), f"Workflow start failed: {workflow_response.text}"
        workflow_data = workflow_response.json()

        assert "workflow_id" in workflow_data
        workflow_id = workflow_data["workflow_id"]
        print(f"✓ Workflow started: {workflow_id}")

        # Step 3: Monitor workflow progress
        print(f"\n⏳ Step 3: Monitoring workflow progress...")
        start_time = time.monotonic()
        last_progress = -1
        last_processor = ""

        while True:
            elapsed = time.monotonic() - start_time
            if elapsed >= MAX_WAIT_SECONDS:
                pytest.fail(
                    f"Workflow did not complete within {MAX_WAIT_SECONDS}s. "
                    f"Last progress: {last_progress}% | Last processor: {last_processor}"
                )

            progress_response = api_client.get(
                f"{API_BASE_URL}/workflows/{workflow_id}/progress", timeout=10
            )

            assert (
                progress_response.status_code == 200
            ), f"Progress check failed: {progress_response.text}"
            progress_data = progress_response.json()

            # Extract progress information
            status = progress_data.get("status", "unknown")
            progress_pct = progress_data.get("progress_pct", 0)
            completed = progress_data.get("completed_processors", 0)
            total = progress_data.get("total_processors", 0)
            current = progress_data.get("current_processor", "")

            # Print progress updates (only if changed)
            if progress_pct != last_progress or current != last_processor:
                print(
                    f"  [{elapsed:.0f}s] Status: {status} | Progress: {progress_pct}% | "
                    f"Processors: {completed}/{total} | Current: {current}"
                )
                last_progress = progress_pct
                last_processor = current

            # Check workflow status
            if status == "completed":
                print(f"✓ Workflow completed successfully!")
                break
            elif status == "failed":
                pytest.fail(f"Workflow failed: {progress_data}")
            elif status == "cancelled":
                pytest.fail(f"Workflow was cancelled: {progress_data}")

            time.sleep(POLL_INTERVAL)

        # Step 4: Verify final results
        print(f"\n✅ Step 4: Verifying final results...")
        final_response = api_client.get(
            f"{API_BASE_URL}/workflows/{workflow_id}/progress", timeout=10
        )

        assert final_response.status_code == 200
        final_data = final_response.json()

        # Verify workflow status
        assert (
            final_data["status"] == "completed"
        ), f"Expected 'completed', got '{final_data['status']}'"
        assert (
            final_data["progress_pct"] == 100
        ), f"Expected 100%, got {final_data['progress_pct']}%"

        # Verify processor counts
        expected_count = len(EXPECTED_PROCESSORS)
        total_processors = final_data.get("total_processors", 0)
        completed_processors = final_data.get("completed_processors", 0)
        assert total_processors == expected_count, (
            f"Expected {expected_count} total processors, got {total_processors}. "
            f"Full response: {final_data}"
        )
        assert completed_processors == expected_count, (
            f"Expected {expected_count} completed processors, got {completed_processors}. "
            f"Full response: {final_data}"
        )

        # Verify all expected processors completed
        completed_names = final_data.get("completed_processor_names", [])
        missing = [p for p in EXPECTED_PROCESSORS if p not in completed_names]
        unexpected = [p for p in completed_names if p not in EXPECTED_PROCESSORS]
        assert not missing, (
            f"Missing processors: {missing}. "
            f"Completed: {completed_names}. Unexpected: {unexpected}"
        )

        print(f"✓ All {expected_count} processors completed successfully:")
        for proc in completed_names:
            print(f"  - {proc}")
