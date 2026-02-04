"""
Integration tests for Temporal worker Prometheus metrics.

These tests verify that the worker can start with Prometheus metrics enabled
and that the metrics endpoint is accessible.

Note: These tests require a running Temporal server. They will be skipped if
Temporal is not available.
"""

import asyncio
import logging
import os
from unittest.mock import patch

import pytest
import requests


@pytest.mark.integration
class TestWorkerMetrics:
    """Integration tests for worker Prometheus metrics."""

    def test_worker_initializes_with_metrics_disabled(self):
        """Test that worker initializes successfully with metrics disabled."""
        from mini_videorag.temporal.run_worker import TemporalWorker

        with patch.dict(os.environ, {"PROMETHEUS_ENABLED": "false"}, clear=False):
            worker = TemporalWorker()

            assert worker.runtime is None
            assert worker.temporal_url is not None

    def test_worker_initializes_with_metrics_enabled(self):
        """Test that worker initializes with metrics enabled."""
        from mini_videorag.temporal.run_worker import TemporalWorker

        with patch.dict(
            os.environ,
            {
                "PROMETHEUS_ENABLED": "true",
                "PROMETHEUS_PORT": "9999",  # Use non-standard port
            },
            clear=False,
        ):
            worker = TemporalWorker()

            # Runtime should be created (not None) when metrics enabled
            assert worker.runtime is not None

    def test_worker_respects_prometheus_env_vars(self):
        """Test that worker respects all Prometheus environment variables."""
        from mini_videorag.temporal.run_worker import TemporalWorker
        import random

        # Test disabled cases (should always return None)
        disabled_cases = [
            "false",
            "False",
            "0",
            "no",
            "",
        ]

        for enabled_value in disabled_cases:
            with patch.dict(
                os.environ,
                {"PROMETHEUS_ENABLED": enabled_value, "PROMETHEUS_PORT": "9999"},
                clear=False,
            ):
                worker = TemporalWorker()
                assert (
                    worker.runtime is None
                ), f"Expected None for PROMETHEUS_ENABLED={enabled_value}"

        # Test one enabled case with unique port to avoid conflicts
        test_port = random.randint(20000, 30000)
        with patch.dict(
            os.environ,
            {"PROMETHEUS_ENABLED": "true", "PROMETHEUS_PORT": str(test_port)},
            clear=False,
        ):
            worker = TemporalWorker()
            assert worker.runtime is not None, f"Expected runtime for PROMETHEUS_ENABLED=true"

    @pytest.mark.slow
    def test_worker_metrics_endpoint_accessibility(self, caplog):
        """
        Test that metrics endpoint is accessible when worker starts.

        Note: This test requires a running Temporal server at localhost:7233.
        It will be skipped if the server is not available.
        """
        from mini_videorag.temporal.run_worker import TemporalWorker

        # Check if Temporal server is available
        try:
            import socket

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex(("localhost", 7233))
            sock.close()

            if result != 0:
                pytest.skip("Temporal server not available at localhost:7233")
        except Exception:
            pytest.skip("Cannot check Temporal server availability")

        # Use a unique port for this test to avoid conflicts
        test_port = 19091

        async def test_worker():
            with patch.dict(
                os.environ,
                {
                    "PROMETHEUS_ENABLED": "true",
                    "PROMETHEUS_PORT": str(test_port),
                    "PROMETHEUS_BIND": "127.0.0.1",
                    "TEMPORAL_URL": "localhost:7233",
                },
                clear=False,
            ):
                worker = TemporalWorker()

                # Try to connect to Temporal
                connected = await worker.connect()

                if not connected:
                    pytest.skip("Failed to connect to Temporal server")

                # Give metrics server a moment to initialize
                await asyncio.sleep(0.5)

                # Try to access metrics endpoint
                try:
                    response = requests.get(f"http://127.0.0.1:{test_port}/metrics", timeout=2)
                    assert response.status_code == 200
                    assert "temporal" in response.text.lower() or "# HELP" in response.text

                finally:
                    # Cleanup
                    await worker.shutdown()

        with caplog.at_level(logging.INFO):
            asyncio.run(test_worker())

        # Verify logs show metrics enabled
        assert "Prometheus metrics enabled" in caplog.text

    def test_worker_continues_on_port_conflict(self, caplog):
        """Test that worker continues gracefully if metrics port is in use."""
        from mini_videorag.temporal.run_worker import TemporalWorker
        import random

        # Bind to port first
        import socket

        # Use random port to avoid conflicts with other tests
        test_port = random.randint(20000, 30000)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            sock.bind(("127.0.0.1", test_port))
            sock.listen(1)

            # Try to create worker with same port
            with patch.dict(
                os.environ,
                {
                    "PROMETHEUS_ENABLED": "true",
                    "PROMETHEUS_PORT": str(test_port),
                    "PROMETHEUS_BIND": "127.0.0.1",
                },
                clear=False,
            ):
                with caplog.at_level(logging.WARNING):
                    worker = TemporalWorker()

                # Worker should still initialize (runtime=None after failure)
                assert worker.runtime is None
                assert f"port {test_port} already in use" in caplog.text
                assert "Worker will continue without metrics" in caplog.text

        finally:
            sock.close()
