"""
Unit tests for Prometheus metrics integration.

Tests the create_temporal_runtime_with_metrics utility function
for various configuration scenarios and error cases.
"""

import logging
from unittest.mock import Mock, patch

import pytest


@pytest.mark.unit
class TestCreateTemporalRuntimeWithMetrics:
    """Test suite for create_temporal_runtime_with_metrics function."""

    def test_create_runtime_disabled(self):
        """Test that disabled metrics returns None."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        runtime = create_temporal_runtime_with_metrics(enabled=False)

        assert runtime is None

    def test_create_runtime_enabled_default_port(self):
        """Test creating runtime with metrics enabled on default port."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        with patch("temporalio.runtime.Runtime") as mock_runtime:
            mock_runtime_instance = Mock()
            mock_runtime.return_value = mock_runtime_instance

            runtime = create_temporal_runtime_with_metrics(enabled=True)

            assert runtime == mock_runtime_instance
            mock_runtime.assert_called_once()

            # Verify TelemetryConfig was created with PrometheusConfig
            call_kwargs = mock_runtime.call_args[1]
            assert "telemetry" in call_kwargs
            telemetry = call_kwargs["telemetry"]
            assert telemetry is not None

    def test_create_runtime_custom_port(self):
        """Test creating runtime with custom port."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        with patch("temporalio.runtime.Runtime") as mock_runtime:
            mock_runtime_instance = Mock()
            mock_runtime.return_value = mock_runtime_instance

            runtime = create_temporal_runtime_with_metrics(
                enabled=True, port=9999, bind_address="127.0.0.1"
            )

            assert runtime == mock_runtime_instance
            mock_runtime.assert_called_once()

    def test_create_runtime_port_conflict_oserror(self, caplog):
        """Test graceful handling of port conflict with OSError."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        with patch("temporalio.runtime.Runtime") as mock_runtime:
            mock_runtime.side_effect = OSError("Address already in use")

            with caplog.at_level(logging.WARNING):
                runtime = create_temporal_runtime_with_metrics(enabled=True, port=9091)

            assert runtime is None
            assert "port 9091 already in use" in caplog.text
            assert "Worker will continue without metrics" in caplog.text

    def test_create_runtime_port_conflict_valueerror(self, caplog):
        """Test graceful handling of port conflict with ValueError (Temporal SDK format)."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        with patch("temporalio.runtime.Runtime") as mock_runtime:
            mock_runtime.side_effect = ValueError(
                "Failed starting Prometheus exporter: Address already in use (os error 48)"
            )

            with caplog.at_level(logging.WARNING):
                runtime = create_temporal_runtime_with_metrics(enabled=True, port=9091)

            assert runtime is None
            assert "port 9091 already in use" in caplog.text
            assert "Worker will continue without metrics" in caplog.text

    def test_create_runtime_bind_error(self, caplog):
        """Test graceful handling of bind errors."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        with patch("temporalio.runtime.Runtime") as mock_runtime:
            mock_runtime.side_effect = OSError("Permission denied")

            with caplog.at_level(logging.WARNING):
                runtime = create_temporal_runtime_with_metrics(enabled=True, port=80)

            assert runtime is None
            assert "failed to bind" in caplog.text

    def test_create_runtime_import_error(self, caplog):
        """Test graceful handling when Temporal SDK is too old."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        # Mock the import to fail
        import sys
        from unittest.mock import MagicMock

        mock_module = MagicMock()
        mock_module.Runtime.side_effect = ImportError("No module named 'temporalio.runtime'")

        with patch.dict(sys.modules, {"temporalio.runtime": mock_module}):
            with caplog.at_level(logging.WARNING):
                runtime = create_temporal_runtime_with_metrics(enabled=True)

            assert runtime is None
            assert "temporalio>=1.18.1" in caplog.text

    def test_create_runtime_unexpected_error(self, caplog):
        """Test graceful handling of unexpected errors."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        with patch("temporalio.runtime.Runtime") as mock_runtime:
            mock_runtime.side_effect = RuntimeError("Unexpected error")

            with caplog.at_level(logging.ERROR):
                runtime = create_temporal_runtime_with_metrics(enabled=True)

            assert runtime is None
            assert "Failed to initialize Prometheus metrics" in caplog.text

    def test_create_runtime_bind_address_formats(self):
        """Test different bind address formats."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        test_cases = [
            ("0.0.0.0", 9091, "0.0.0.0:9091"),
            ("127.0.0.1", 9092, "127.0.0.1:9092"),
            ("localhost", 9093, "localhost:9093"),
        ]

        for bind_address, port, expected_bind in test_cases:
            with patch("temporalio.runtime.Runtime") as mock_runtime:
                mock_runtime_instance = Mock()
                mock_runtime.return_value = mock_runtime_instance

                runtime = create_temporal_runtime_with_metrics(
                    enabled=True, port=port, bind_address=bind_address
                )

                assert runtime == mock_runtime_instance

    def test_create_runtime_logging_success(self, caplog):
        """Test that success is logged appropriately."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        with patch("temporalio.runtime.Runtime") as mock_runtime:
            mock_runtime_instance = Mock()
            mock_runtime.return_value = mock_runtime_instance

            with caplog.at_level(logging.INFO):
                runtime = create_temporal_runtime_with_metrics(enabled=True, port=9091)

            assert runtime is not None
            assert "Prometheus metrics enabled" in caplog.text
            assert "http://0.0.0.0:9091/metrics" in caplog.text

    def test_create_runtime_disabled_logging(self, caplog):
        """Test that disabled state is logged at debug level."""
        from mini_videorag.monitoring.prometheus import create_temporal_runtime_with_metrics

        with caplog.at_level(logging.DEBUG):
            runtime = create_temporal_runtime_with_metrics(enabled=False)

        assert runtime is None
        assert "Prometheus metrics disabled" in caplog.text
