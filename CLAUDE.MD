# Mini VideoRAG - Developer Guide

Clean-architecture framework for multi-modal video analysis with strict separation of concerns.

---

## Architecture

### Package Structure

Mini VideoRAG is a batteries-included application with clean architecture principles:

```
mini_videorag/
├── core/                      # Framework-agnostic business logic
│   ├── processor.py           # BaseVideoProcessor interface
│   ├── pipeline.py            # DAG workflow execution
│   ├── video_rag.py           # VideoRAG context manager
│   ├── video_rag_session.py   # VideoRAGSession (reusable)
│   ├── formatters.py          # Output formatting registry
│   ├── metadata_builder.py    # Metadata extraction for RAG
│   ├── llm.py                 # Core LLM interface
│   ├── storage.py             # Storage interface and helpers
│   └── exceptions.py          # Custom exception hierarchy
│
├── processors/                # Video analysis processors
│   ├── factory.py             # ProcessorFactory (lazy loading)
│   └── [processor_type]/      # Processor implementations
│
├── types/                     # Pydantic models
│   ├── video_rag.py           # VideoRAGSessionConfig, VideoRAGAnswer, DetailedAnswer
│   ├── pipeline.py            # WorkflowStepConfig
│   └── temporal.py            # WorkflowProgress, WorkflowResult, TemporalConfig
│
├── utils/                     # Generic utilities
│   ├── config_loader.py       # YAML config loading + VIDEORAG_CONFIG_FILE env var
│   ├── output_manager.py      # Save results to disk
│   ├── path_resolver.py       # Multi-path resolution (local, HTTP, S3)
│   ├── audio_utils.py         # Audio extraction helpers
│   ├── debug_visualizer.py    # Debug visualization tools
│   ├── download_video.py      # Video download utilities
│   ├── clip_video.py          # Video clipping utilities
│   └── logger.py              # Tier-based logging system
│
├── llm/                       # LLM abstraction layer
│   ├── litellm_provider.py    # LiteLLM wrapper for multi-provider support
│   └── factory.py             # LLMFactory (future Ollama/LLaVA integration)
│
├── storage/                   # Object storage abstraction
│   ├── factory.py             # Storage factory
│   └── s3_storage.py          # S3-compatible storage (MinIO, AWS S3)
│
├── temporal/                  # Temporal workflows and API
│   ├── activities/            # Temporal activity wrappers
│   │   └── processor_activity.py      # Generic processor activity
│   ├── workflows/             # Temporal workflow definitions
│   │   └── video_pipeline_workflow.py    # DAG workflow
│   ├── converters/            # Serialization
│   │   └── pydantic_converter.py         # Pydantic data converter
│   ├── run_worker.py          # Worker entry point
│   └── api/                   # FastAPI for Temporal (HTTP → Workflows)
│       ├── app.py             # FastAPI application factory
│       ├── routes_base.py     # RouteHandler base class
│       ├── dependencies.py    # Dependency injection
│       ├── routes/            # Domain-organized routers
│       │   ├── system.py      # Health, activities listing
│       │   ├── workflows.py   # Workflow lifecycle (start, progress, result)
│       │   └── storage.py     # Storage operations (upload, list, URLs)
│       ├── schemas/           # Pydantic request/response models
│       │   ├── system.py      # System schemas
│       │   ├── workflows.py   # Workflow schemas
│       │   └── storage.py     # Storage schemas
│       └── services/          # Business logic layer
│           ├── workflow_service.py    # Temporal workflow operations
│           └── storage_service.py     # Storage abstraction
│
├── constants/                 # Code-level constants
│   └── prompts.py             # VIDEO_RAG_SYSTEM_PROMPT
│
└── monitoring/                # Observability
    └── prometheus.py          # Prometheus metrics setup
```

### Design Principles

1. **Clean Core**: Core business logic (core/, processors/, types/) independent of frameworks
2. **Temporal-First**: Temporal (temporal/) is self-contained with workflows, activities, services, and FastAPI
3. **Lazy Loading**: ML dependencies loaded only when processors are used
4. **Factory Pattern**: All processors via `ProcessorFactory` (never direct imports)
5. **Type-Safe Config**: Pydantic models with validation
6. **DAG Workflow**: Configurable processor execution with dependencies
7. **Thread-Safe**: Class-level locks for concurrent vector store access
8. **Resource Management**: Proper connection cleanup and function-scoped state
9. **Storage Abstraction**: Pluggable storage backends (S3, MinIO)
10. **Multi-Provider LLM**: LiteLLM for 100+ LLM providers (OpenAI, Anthropic, Ollama, etc.)
11. **Modular API**: Domain-organized routers with service layer separation (routes, schemas, services)

---

## Critical Rules

### Processor Instantiation

**ALWAYS use ProcessorFactory** - Direct imports defeat lazy loading:

```python
# ✅ CORRECT - Lazy loading
from mini_videorag.processors import ProcessorFactory

factory = ProcessorFactory()
ocr = factory.create("ocr")  # ML dependencies loaded here

# ❌ WRONG - Loads ML dependencies immediately
from mini_videorag.processors.ocr.easy_ocr import EasyOCRProcessor
```

### Lazy Imports in Tests

**ALWAYS import inside test functions** to avoid loading ML dependencies:

```python
# ✅ CORRECT - Lazy import
def test_initialization():
    from mini_videorag.processors.ocr.easy_ocr import EasyOCRProcessor
    processor = EasyOCRProcessor()

# ❌ WRONG - Module-level import
from mini_videorag.processors.ocr.easy_ocr import EasyOCRProcessor

def test_initialization():
    processor = EasyOCRProcessor()
```

---

## Device Management (GPU/CPU)

All ML processors support device selection:

**Supported devices:**
- `mps` - Apple Silicon GPU (M1/M2/M3/M4)
- `cuda:0`, `cuda:1` - NVIDIA GPUs
- `cpu` - CPU-only execution
- Auto-detection (default): MPS → CUDA → CPU

**Configure in `config/video_rag_config.yml`:**
```yaml
processors:
  transcription:
    provider: hf_whisper
    device: mps          # Apple Silicon GPU

  ocr:
    provider: easyocr
    device: cuda:0       # NVIDIA GPU 0

  person_detection:
    provider: yolo
    device: cpu          # Force CPU
```

**Standard device detection pattern:**
```python
def __init__(self, device: Optional[str] = None):
    if device is None:
        import torch
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda:0"
        else:
            self.device = "cpu"
    else:
        self.device = device
```

**Processors with device support:**
- HFWhisperProcessor (transcription)
- EasyOCRProcessor (ocr)
- YOLOPersonDetectionProcessor (person_detection)
- YOLOObjectDetectionProcessor (object_detection)
- HFBrandDetectionProcessor (brand_detection)
- HFContentSafetyProcessor (content_safety)

---

## Processor Workflow (DAG Execution)

Processors run in dependency order using `WorkflowStepConfig`:

**Configure in `config/video_rag_config.yml`:**
```yaml
workflow:
  # Stage 1: Centralized frame extraction
  frame_extraction:
    depends_on: []
    enabled: true

  # Stage 1: Non-frame processors (run in parallel)
  transcription:
    depends_on: []
    enabled: true

  # Stage 2: Frame-based processors (reuse frames from frame_extraction)
  ocr:
    depends_on: ["frame_extraction"]
    enabled: true

  person_detection:
    depends_on: ["frame_extraction"]
    enabled: true

  object_detection:
    depends_on: ["frame_extraction"]
    enabled: true

  brand_detection:
    depends_on: ["frame_extraction"]
    enabled: true

  content_safety:
    depends_on: ["frame_extraction"]
    enabled: true

  # Stage 3: Processors with multiple dependencies
  subtitle_check:
    depends_on: ["ocr", "transcription"]
    enabled: true
```

**Frame Extraction Optimization:**

All frame-based processors (`ocr`, `person_detection`, `object_detection`, `brand_detection`, `content_safety`) now support **optional frame reuse**:
- When `frames_dir` parameter is provided, processors use pre-extracted frames (efficient)
- When `frames_dir` is not provided, processors extract frames on-the-fly (backward compatible)
- In workflow mode with `frame_extraction` dependency, frames are automatically shared
- **Benefit**: Single frame extraction instead of redundant extraction per processor (75% reduction in overhead)

**Load workflow:**
```python
from mini_videorag.utils.config_loader import load_video_rag_config, create_pipeline_from_config

config = load_video_rag_config()
pipeline = create_pipeline_from_config(config)

# Processors run in dependency order
results = pipeline.run_all("video.mp4", "video_123")
```

**Programmatic workflow with conditions:**
```python
from mini_videorag.types import WorkflowStepConfig
from mini_videorag.core.pipeline import ProcessorPipeline

workflow = {
    "transcription": WorkflowStepConfig(depends_on=[], enabled=True),
    "ocr": WorkflowStepConfig(depends_on=[], enabled=True),
    "subtitle_check": WorkflowStepConfig(
        depends_on=["transcription", "ocr"],
        enabled=True,
        condition=lambda results: results.get("ocr", {}).get("success", False)
    )
}

pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)
```

---

## VideoRAG Usage Patterns

### Context Manager (Simple)

Best for scripts and one-off analysis:

```python
from mini_videorag.core.video_rag import VideoRAG

with VideoRAG(pipeline) as rag:
    rag.init("video.mp4", num_frames=10)
    answer = rag.ask("Does this have subtitles?")
    print(answer.answer)
```

### Session (Advanced)

Best for services/APIs with manual control:

```python
from mini_videorag.core.video_rag_session import VideoRAGSession

session = VideoRAGSession(pipeline)
session.initialize("video.mp4", num_frames=10)
answer = session.ask("Does this have subtitles?")
session.cleanup()
```

### Custom Output Schemas

Use Pydantic models for structured responses:

```python
from mini_videorag.types import DetailedAnswer, VideoRAGAnswer
from pydantic import BaseModel, Field

# Default: VideoRAGAnswer (answer + confidence_score)
session = VideoRAGSession(pipeline)

# Built-in detailed schema
session = VideoRAGSession(pipeline, output_schema=DetailedAnswer)

# Custom schema
class MyAnswer(BaseModel):
    answer: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    reasoning: str
    sources: list[str] = Field(default_factory=list)

session = VideoRAGSession(pipeline, output_schema=MyAnswer)
```

---

## Outputs System

Save all processor results to disk for inspection:

**Enable in `config/video_rag_config.yml`:**
```yaml
outputs:
  enabled: true
  base_dir: outputs
  save_images: true
  generate_markdown: true
  debug_visualizations: true
```

**Automatic saving:**
```python
from mini_videorag.utils.config_loader import load_video_rag_config, create_pipeline_from_config

config = load_video_rag_config()
pipeline = create_pipeline_from_config(config)  # OutputManager attached

# Results saved to outputs/{video_id}_{timestamp}/
results = pipeline.run_all("video.mp4", "video_123")
```

**Output structure:**
```
outputs/{video_id}_{timestamp}/
├── frames/                    # Extracted frames
├── annotated_frames/          # Frames with detection annotations
├── metadata.json              # Pipeline metadata
├── pipeline_results.json      # All results
├── index.md                   # Human-readable report
├── processors/
│   └── {processor}/
│       ├── result.json        # Full result
│       ├── summary.txt        # One-line summary
│       └── content.txt        # Formatted output
└── video_rag/
    └── questions/
        └── question_N.json    # Q&A pairs
```

---

## Type-Safe Configuration (Pydantic Models)

All major configurations use Pydantic for type safety:

### VideoRAGSessionConfig

```python
from mini_videorag.types import VideoRAGSessionConfig

config = VideoRAGSessionConfig(
    vlm_model="openai/gpt-4o-mini",
    similarity_top_k=5,
    chunk_size=1500,
    chunk_overlap=300,        # Validated: must be < chunk_size
    enable_subtitle_check=True
)

session = VideoRAGSession(pipeline=pipeline, session_config=config)
```

### WorkflowStepConfig

```python
from mini_videorag.types import WorkflowStepConfig

workflow = {
    "ocr": WorkflowStepConfig(
        depends_on=["frame_extraction"],
        enabled=True,
        condition=lambda results: results.get("frame_extraction", {}).get("success", False)
    )
}
```

**Benefits:**
- ✅ Field validation at initialization
- ✅ Type hints and IDE autocomplete
- ✅ Self-documenting configuration
- ✅ `.from_dict()` classmethod for YAML loading

---

## Code Quality Standards

### Utils Organization

**Principle**: Generic utilities in `utils/`, provider-specific in processor packages.

**Keep in `utils/`:**
- ✅ Generic, framework-agnostic utilities
- ✅ Reusable across multiple processors
- ✅ Pure operations with no provider dependencies

**Move to processor package:**
- ✅ Provider-specific implementation details
- ✅ Tightly coupled to one processor type

**Examples:**
```python
# Generic utilities (in utils/)
from mini_videorag.utils.audio_utils import video_to_audio      # Used by multiple processors
from mini_videorag.utils.config_loader import load_video_rag_config

# Provider-specific (in processor packages)
from mini_videorag.processors.music_detection.shazam_utils import audio_recognize  # Shazam-only
```

### Error Handling

Use custom exception hierarchy:

```python
from mini_videorag.core.exceptions import (
    VideoLoadError,
    ModelInitError,
    ProcessingError,
    InsufficientDataError,
)

try:
    # processing
except VideoLoadError as e:
    logger.error(f"Failed - video load error: {e}", exc_info=True)
    return ProcessorResult(
        processor_name=self.name,
        video_id=video_id,
        success=False,
        error=f"VideoLoadError: {e}",
    )
```

### Lazy Model Initialization

Standard pattern for all ML processors:

```python
def __init__(self):
    self.model = None  # Lazy-loaded

def _init_model(self):
    """Lazy initialization of ML model."""
    if self.model is None:
        try:
            self.logger.info(f"Loading model on {self.device}")
            self.model = load_model()
            self.model.to(self.device)
        except Exception as e:
            raise ModelInitError(f"Failed to load model: {e}") from e

def process(self, video_path: str, video_id: str, **kwargs) -> ProcessorResult:
    """Process triggers lazy loading."""
    self._init_model()  # Only loads on first call
    # ... use self.model ...
```

---

## Testing Strategy

### Test Organization

```
tests/
├── test_processor_factory.py       # Centralized processor initialization tests
├── test_formatters_common.py       # Centralized formatter tests
├── processors/
│   └── [processor_type]/
│       └── test_[impl].py          # Business logic tests
└── TESTING_GUIDE.md                # Comprehensive testing docs
```

### Test Markers

```python
@pytest.mark.unit                # Fast, no external dependencies
@pytest.mark.integration         # Real dependencies
@pytest.mark.slow                # >10 seconds
@pytest.mark.requires_download   # Downloads models/files
```

### Running Tests

```bash
# Fast CI mode (skip slow tests and model downloads - RECOMMENDED)
make test-ci
pytest -m "not slow and not requires_download"

# Full test suite (includes model downloads - SLOW)
make test
pytest

# Run specific marker
pytest -m "unit"
pytest -m "requires_download"
```

### CI/CD Best Practice

Skip model downloads in CI to save time:
- **Fast mode**: 1-3 minutes (skips downloads)
- **Full mode**: 10-30+ minutes (downloads Whisper, YOLO, etc.)

**Marking download-heavy tests:**
```python
@pytest.mark.integration
@pytest.mark.requires_download
def test_model_loading(self):
    """Test that downloads and loads whisper-large-v3 model."""
    processor = HFWhisperProcessor(model_id="openai/whisper-large-v3")
    processor._init_pipeline()  # Downloads ~3GB model
    assert processor._pipe is not None
```

**See `tests/TESTING_GUIDE.md` for comprehensive documentation.**

---

## Temporal Workflows (Async Processing)

Mini VideoRAG includes production-ready Temporal integration for long-running, distributed video processing pipelines.

### Architecture

**Design**: Temporal workflows execute the same DAG logic as `ProcessorPipeline` but with:
- Automatic retries and fault tolerance
- State persistence across failures
- Progress tracking via queries
- Horizontal worker scaling

**Components**:
```
mini_videorag/temporal/
├── activities/
│   └── processor_activity.py      # Generic activity wrapper (all processors)
├── workflows/
│   └── video_pipeline_workflow.py    # DAG workflow orchestration
├── converters/
│   └── pydantic_converter.py         # Pydantic serialization for Temporal
└── run_worker.py                     # Worker entry point
```

### ProcessorActivity (Generic Wrapper)

Single activity executes any processor via `ProcessorFactory`:

```python
from mini_videorag.processors.factory import ProcessorFactory
from mini_videorag.temporal.activities import ProcessorActivity

# In worker initialization
factory = ProcessorFactory()
activity = ProcessorActivity(factory)

# Activity executed by Temporal
result = await execute_activity(
    "process_video",
    args=["transcription", "s3://bucket/video.mp4", "video_123"],
    kwargs={"language": "en"}
)
```

**Key features**:
- ✅ Preserves lazy loading (ML models loaded on-demand)
- ✅ Serializes `ProcessorResult` to JSON (sanitizes numpy arrays, PIL images)
- ✅ Sends heartbeats for long-running processors
- ✅ Zero processor code changes needed
- ✅ **Multi-path support**: Local files, HTTP(S) URLs, S3/MinIO paths (see Path Resolution below)

### VideoPipelineWorkflow (DAG Execution)

Workflow mirrors `ProcessorPipeline._resolve_execution_order`:

```python
from temporalio.client import Client
from mini_videorag.temporal.workflows import VideoPipelineWorkflow
from mini_videorag.utils.config_loader import load_video_rag_config

# Load workflow config from YAML
config = load_video_rag_config()
workflow_config = {
    name: step.model_dump()
    for name, step in config["workflow"].items()
}

# Start workflow
client = await Client.connect("localhost:7233")
result = await client.execute_workflow(
    VideoPipelineWorkflow.run,
    args=[
        "s3://bucket/video.mp4",  # video_path
        "video_123",               # video_id
        workflow_config,           # Same YAML config
        {}                         # processor kwargs
    ],
    id="video-pipeline-video_123",
    task_queue="video-processing"
)

print(f"Completed: {result['completed_processors']}/{result['total_processors']}")
```

**Workflow features**:
- ✅ Topological sort (same algorithm as `ProcessorPipeline`)
- ✅ Dependency checking (runs processors in order)
- ✅ Configurable retries (per-activity retry policies)
- ✅ Progress queries (`get_progress()`)
- ✅ Graceful degradation (failed processors don't stop pipeline)
- ✅ **Type-safe Pydantic serialization** (see Type Safety below)


**Type Organization**:
```python
# Core domain type (lives in core/processor.py)
from mini_videorag.core.processor import ProcessorResult

# Temporal-specific types (lives in types/temporal.py)
from mini_videorag.types.temporal import (
    WorkflowProgress,      # Progress query result
    WorkflowResult,        # Final workflow output
    TemporalConfig,        # Temporal configuration
    TemporalActivityConfig,  # Activity timeouts/retries
    RetryConfig,           # Retry policy
)
```

**Usage in Workflows**:
```python
from mini_videorag.core.processor import ProcessorResult
from mini_videorag.types.temporal import WorkflowProgress, WorkflowResult

@workflow.defn
class VideoPipelineWorkflow:
    def __init__(self):
        # Type-safe: Dict[str, ProcessorResult] instead of Dict[str, Any]
        self.results: Dict[str, ProcessorResult] = {}
    
    @workflow.query
    def get_progress(self) -> Dict[str, Any]:
        # Returns validated WorkflowProgress
        return WorkflowProgress(
            total_processors=self.total_processors,
            completed_processors=self.completed_processors,
            current_processor=self.current_processor,
            progress_pct=self.completed_processors / self.total_processors * 100,
            completed_processor_names=list(self.results.keys()),
        ).model_dump()
    
    async def run(...) -> Dict[str, Any]:
        # Returns validated WorkflowResult
        return WorkflowResult(
            video_id=video_id,
            results=self.results,  # Dict[str, ProcessorResult]
            total_processors=self.total_processors,
            completed_processors=self.completed_processors,
        ).model_dump()
```

**Worker Setup**:
```python
from mini_videorag.temporal.converters import pydantic_data_converter

# Connect with Pydantic converter
client = await Client.connect(
    "localhost:7233",
    data_converter=pydantic_data_converter  # Enables Pydantic serialization
)
```

**Implementation**: Adapted from [Temporal Python samples](https://github.com/temporalio/samples-python/blob/main/pydantic_converter_v1/converter.py)

### Configuration

Same YAML config drives both synchronous pipeline and Temporal workflow:

```yaml
# config/video_rag_config.yml

# Workflow DAG (used by both ProcessorPipeline and VideoPipelineWorkflow)
workflow:
  transcription:
    depends_on: []
    enabled: true
  ocr:
    depends_on: []
    enabled: true
  subtitle_check:
    depends_on: ["ocr", "transcription"]
    enabled: true

# Temporal-specific settings
temporal:
  activity:
    start_to_close_timeout_minutes: 30
    heartbeat_timeout_minutes: 2
    retry:
      maximum_attempts: 3
      non_retryable_errors:
        - ModelInitError
        - VideoLoadError
  workflow:
    execution_timeout_minutes: 120
```

### Path Resolution (Multi-Path Support)

**NEW**: `ProcessorActivity` automatically resolves **4 video path types** before processor execution:

```python
# All these paths work seamlessly:

# 1. Local filesystem (quick testing)
video_path = "/path/to/video.mp4"

# 2. HTTP(S) URLs (public videos)
video_path = "https://example.com/video.mp4"

# 3. S3 paths (production)
video_path = "s3://bucket/video.mp4"

# 4. MinIO paths (local development)
video_path = "s3://videos/video.mp4"
```

**How it works**:
- `ProcessorActivity.run()` calls `resolve_video_path(video_path)` before processor execution
- Utility downloads remote files to temp directory (auto-cleaned by Temporal)
- Processors always receive valid local filesystem paths
- **Zero processor code changes needed**

**Implementation**: `mini_videorag/utils/path_resolver.py`

```python
from mini_videorag.utils.path_resolver import resolve_video_path

# Automatically handles all path types
local_path = resolve_video_path("s3://bucket/video.mp4")
# → Downloads to /tmp/videorag_xyz/video.mp4
```

**Configuration for S3/MinIO paths**:
```bash
# Required environment variables
export STORAGE_TYPE=minio              # or "s3"
export STORAGE_BUCKET_NAME=videos
export STORAGE_ENDPOINT_URL=http://localhost:9000  # MinIO
export STORAGE_ACCESS_KEY=minioadmin
export STORAGE_SECRET_KEY=minioadmin
```

**Error handling**:
- Local path not found → `FileNotFoundError`
- HTTP download fails → `RuntimeError`
- S3 download fails → `ValueError`
- Missing env vars → `ValueError` with clear message

### Worker Setup

Existing worker command auto-registers `ProcessorActivity`:

```bash
# Start worker
python -m mini_videorag.temporal.run_worker
```

**Worker registers**:
- `ProcessorActivity` (factory-based)
- `VideoPipelineWorkflow` (DAG orchestration)

### Query Progress

Clients can query workflow state in real-time:

```python
# Get workflow handle
handle = client.get_workflow_handle("video-pipeline-video_123")

# Query progress
progress = await handle.query("get_progress")
print(f"Progress: {progress['progress_pct']:.1f}%")
print(f"Current processor: {progress['current_processor']}")
print(f"Completed: {progress['completed_processor_names']}")
```

### Design Decisions

**Why generic activity?**
- Single activity handles all 9+ processor types
- New processors automatically work (via factory registration)
- Reduces code duplication (1 activity vs 9+ activities)

**Why reuse workflow config?**
- Single source of truth (YAML defines DAG)
- Same dependencies work in sync/async modes
- No config duplication

**Why serialize ProcessorResult?**
- Temporal requires JSON-serializable data
- Sanitizes non-serializable objects (numpy, PIL)
- Preserves all metadata that matters (dicts, lists, primitives)

**Why heartbeats?**
- Long-running processors (transcription: 5-15 min)
- Prevents activity timeout
- Signals worker liveness

### Testing

Unit tests verify serialization, type safety, and execution:

```bash
# Pydantic converter tests
pytest tests/unit/temporal/test_pydantic_converter.py -v -m unit

# Temporal types tests
pytest tests/unit/types/test_temporal_types.py -v -m unit

# Activity tests
pytest tests/unit/temporal/test_processor_activity.py -v -m unit
```

**Tests cover**:
- ✅ Pydantic converter serialization (ProcessorResult, WorkflowResult, WorkflowProgress)
- ✅ Temporal type validation (field constraints, required fields)
- ✅ Activity initialization and execution
- ✅ ProcessorResult serialization
- ✅ Metadata sanitization (numpy, PIL removal)
- ✅ Processor execution via factory
- ✅ Kwargs passing to processors

### Integration Benefits

1. **Zero Breaking Changes**: Existing code unaffected
2. **Minimal Code**: ~350 lines (activity + workflow + tests)
3. **Reuses Everything**: ProcessorFactory, WorkflowStepConfig, config YAML
4. **Production-Ready**: Fault tolerance, retries, observability
5. **Scalable**: Horizontal worker scaling (multiple replicas)

### Future Enhancements

- Workflow signals (pause/resume)
- Child workflows (per-processor isolation)
- Workflow versioning (rolling updates)

---

## Monitoring and Observability

Mini VideoRAG includes Prometheus metrics for monitoring Temporal worker health and performance.

### Overview

**Components**:
- Worker exposes Temporal SDK metrics at port 9091
- Prometheus container scrapes and stores metrics (port 9090)
- 7-day retention for time-series data

**Status**: ✅ Production-ready

#### Configuration

**Environment Variables:**
```bash
# Enable Prometheus metrics (default: false)
PROMETHEUS_ENABLED=true

# Metrics endpoint port (default: 9091)
PROMETHEUS_PORT=9091

# Bind address (default: 0.0.0.0 for Docker, use 127.0.0.1 for local-only)
PROMETHEUS_BIND=0.0.0.0
```

**Docker Compose (`docker-compose.prod.yml`):**
```yaml
# Worker exposes metrics
worker:
  ports:
    - "9091:9091"
  environment:
    PROMETHEUS_ENABLED: ${PROMETHEUS_ENABLED:-true}

# Prometheus scrapes worker
prometheus:
  image: prom/prometheus:latest
  ports:
    - "9090:9090"
  volumes:
    - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro
```

#### Available Metrics

Temporal SDK automatically exposes the following metrics:

**Activity Metrics:**
- `temporal_activity_execution_latency_seconds` - Activity execution time
- `temporal_activity_execution_failed_total` - Activity failures count
- `temporal_activity_task_queue_latency_seconds` - Time spent in task queue

**Workflow Metrics:**
- `temporal_workflow_execution_latency_seconds` - Workflow execution time
- `temporal_workflow_execution_failed_total` - Workflow failures count

**Worker Health:**
- `temporal_worker_task_slots_available` - Available task slots
- `temporal_worker_task_slots_used` - Used task slots

#### Accessing Metrics

**Local Development:**
```bash
# Enable metrics
export PROMETHEUS_ENABLED=true
export PROMETHEUS_PORT=9091

# Start worker
python -m mini_videorag.temporal.run_worker

# Access metrics endpoint
curl http://localhost:9091/metrics
```

**Docker Deployment:**
```bash
# Start full stack (includes Prometheus)
docker-compose -f docker-compose.prod.yml up

# Access worker metrics directly
curl http://localhost:9091/metrics

# Access Prometheus UI
open http://localhost:9090

# Query examples in Prometheus:
# - temporal_activity_execution_latency_seconds
# - temporal_worker_task_slots_available
```

#### Architecture

**Files:**
```
mini_videorag/monitoring/prometheus.py  # Runtime creation utility
mini_videorag/temporal/run_worker.py    # Worker with metrics
monitoring/prometheus.yml                # Scrape config (15s intervals)
docker-compose.prod.yml                  # Prometheus container
```

**Design:**
- Environment variable configuration (Docker-friendly)
- Graceful degradation (continues without metrics if unavailable)
- Temporal SDK built-in metrics (no external dependencies)
- Zero processor code changes (automatic instrumentation)

#### Testing

**Unit Tests:**
```bash
# Test prometheus runtime creation
pytest tests/unit/monitoring/test_prometheus.py -v -m unit
```

**Integration Tests:**
```bash
# Test worker initialization with metrics
pytest tests/integration/temporal/test_worker_metrics.py -v -m integration
```

### Prometheus UI

**Access**: http://localhost:9090 (when using `docker-compose.prod.yml`)

**Useful Queries:**
```promql
# Activity execution time (p95)
histogram_quantile(0.95, rate(temporal_activity_execution_latency_seconds_bucket[5m]))

# Failed activities rate
rate(temporal_activity_execution_failed_total[5m])

# Worker capacity
temporal_worker_task_slots_available
```

**Data Retention**: 7 days (configurable via `--storage.tsdb.retention.time` in docker-compose)

### Best Practices

1. **Enable in production** - Set `PROMETHEUS_ENABLED=true`
2. **Monitor worker capacity** - Alert on `temporal_worker_task_slots_available < 2`
3. **Track failures** - Alert on `rate(temporal_activity_execution_failed_total[5m]) > 0.1`
4. **P95 latency** - Monitor `histogram_quantile(0.95, temporal_activity_execution_latency_seconds_bucket)`

### Future Enhancements

- Grafana dashboards (Temporal + video processing)
- Custom metrics (per-processor duration, frame counts)
- API metrics (FastAPI endpoints)

---

## Refactoring History

Key refactorings already completed (for context, not actionable):

- **API Restructuring**: Modular router architecture — domain-specific routers, service layer, schemas by domain
- **Production Hardening**: Thread-safe vector stores, function-scoped state, Pydantic ProcessorResult, configurable VLM limits
- **Test Consolidation**: Centralized parametrized tests for processor init and formatters
- **Metadata Alignment**: Semantic namespaced keys (`transcription_*`, `visual_*`, `audio_*`, `video_*`), CSV format for lists
- **Exception Cleanup**: Unified `_handle_processor_error()` with `_ERROR_MESSAGES` mapping
- **Dead Code Removal (2025-01)**: Removed `VectorSearchResult`, `save_vector_stores`, 4 unused exceptions, `config_mapper.py`, `result_accessor.py`, `LLMConfig`, `TranscriptVideoActivity`, `WorkerConfig`

---

## Adding New Features

**For adding a new processor**, see `CONTRIBUTING.md` for step-by-step guide.

**Key steps:**
1. Create processor module structure
2. Implement base class (`BaseXProcessor`)
3. Implement processor (`YourProcessor`)
4. Create formatter (`@register_formatter`)
5. Register in `ProcessorFactory`
6. Add to `config/video_rag_config.yml`
7. Add to centralized tests (`test_processor_factory.py`, `test_formatters_common.py`)
8. Create business logic tests

---

## Environment Variables

```bash
# OpenAI API (optional - for transcription)
OPENAI_API_KEY=sk-...

# Storage (MinIO for local development)
STORAGE_TYPE=minio
STORAGE_ENDPOINT_URL=http://localhost:9000
STORAGE_BUCKET_NAME=videos

# LLM for RAG (default: ollama/llama3.2)
LLM_MODEL=openai/gpt-4o-mini
LLM_TEMPERATURE=0.7

# Logging (optional - can use config/video_rag_config.yml)
LOG_LEVEL=INFO

# Prometheus Metrics (Temporal Worker)
PROMETHEUS_ENABLED=true          # Enable metrics endpoint (default: false)
PROMETHEUS_PORT=9091             # Metrics port (default: 9091)
PROMETHEUS_BIND=0.0.0.0          # Bind address (default: 0.0.0.0)
```

---

## Development Commands

```bash
# Testing
make test-ci             # Fast CI mode (recommended)
make test                # Full suite
make test-all            # All Python versions (3.10, 3.11, 3.12)

# Code Quality
make lint                # Pylint + mypy + format-check
make format              # Auto-format with black
make type-check          # Type checking only

# Tox
tox -e py310             # Test on Python 3.10
tox -e lint              # Linting
tox -e all-checks        # All checks
```

---

## Processor Extensibility

Mini VideoRAG supports custom processors via three methods:

### 1. Runtime Registration API

Register processors programmatically without modifying source code:

```python
from mini_videorag.processors import ProcessorFactory

factory = ProcessorFactory()
factory.register_processor(
    processor_type="scene_detection",
    provider="opencv",
    class_path="my_package.processors:OpenCVSceneDetector",
    set_as_default=True
)

processor = factory.create("scene_detection")
```

**Key Features:**
- ✅ Instance-level registration (thread-safe, isolated per factory)
- ✅ No breaking changes to existing code
- ✅ Lazy loading preserved
- ✅ Supports new processor types and additional providers for existing types

### 2. Entry Points (Plugin System)

Create installable processor packages using setuptools entry points:

```toml
# Third-party package: pyproject.toml
[project.entry-points."mini_videorag.processors"]
scene_detection.opencv = "videorag_custom.processors:OpenCVSceneDetector"
sentiment.transformers = "videorag_custom.processors:SentimentProcessor"
```

**Usage:**
```python
# Auto-discover all installed plugins
factory = ProcessorFactory(auto_discover=True)

# Or manually discover
factory = ProcessorFactory()
count = factory.discover_plugins()
print(f"Discovered {count} plugins")
```

**Entry Point Format:**
- Group: `mini_videorag.processors`
- Name: `{processor_type}.{provider}`
- Value: `{module.path}:{ClassName}`

### 3. YAML Configuration

Register processors via configuration file with zero code changes:

```yaml
# config/video_rag_config.yml
custom_processors:
  - processor_type: scene_detection
    provider: opencv
    class_path: "my_package.processors:OpenCVSceneDetector"
    default: true  # Set as default provider

  - processor_type: sentiment
    provider: transformers
    class_path: "sentiment_pkg.hf:TransformersSentiment"
    default: false
```

**Usage:**
```python
from mini_videorag.utils.config_loader import load_video_rag_config, create_pipeline_from_config

# Load config with custom processors
config = load_video_rag_config("config/video_rag_config.yml")

# Custom processors automatically registered
pipeline = create_pipeline_from_config(config)

# Use custom processor
processor = pipeline.processor_factory.create("scene_detection")
```

**Benefits:**
- ✅ Zero code changes required
- ✅ Configuration-driven architecture
- ✅ Easy to enable/disable processors
- ✅ Version control friendly
- ✅ Perfect for deployment scenarios

See **CONTRIBUTING.md** for detailed plugin development guide.

---

## Docker Optimization Strategy

### Image Architecture

Mini VideoRAG uses **role-based Docker images** with optimized layer caching:

| Image | Size | Dependencies | Use Case |
|-------|------|--------------|----------|
| **API** (`Dockerfile.api`) | ~6GB | FastAPI + Temporal + Processors* | REST API, workflow orchestration |
| **Worker** (`Dockerfile.worker`) | ~6GB | All ML processors + Temporal + API* | Video processing, ML inference |

\* *Both images currently require all dependencies due to import architecture (see "Current Limitation" below)*

### Benefits

**1. Optimized Layer Caching**
- System dependencies cached separately from code
- Code changes don't invalidate dependency layers
- Faster rebuilds during development (15-20 min → 2-3 min)

**2. Independent Scaling**
- Scale API horizontally for HTTP traffic
- Scale Worker based on ML processing load
- Dedicated resource allocation (CPU for API, GPU for Worker)
- Cost-efficient operational boundaries

**3. Clear Separation of Concerns**
- API handles HTTP requests and workflow orchestration
- Worker handles video processing and ML inference
- Each service has dedicated configuration and monitoring

**4. Development Workflow**
- Faster local builds with cached layers
- Test API changes without rebuilding ML stack
- Clear service boundaries for debugging

### Current Limitation: Import Architecture

**Issue**: The `temporal` module has cross-dependencies that prevent true size optimization:

```python
# temporal/__init__.py imports BOTH:
from mini_videorag.temporal.api.routes_base import RouteHandler  # Needs FastAPI
from mini_videorag.temporal.activities import ProcessorActivity  # Needs processors

# processors/__init__.py eagerly imports ALL processors:
from .music_detection.shazam_music_detection import ShazamMusicDetectionProcessor  # Needs shazamio_core
```

**Result**: Both API and Worker need `[api,temporal,processors]` extras installed.

**Impact**: 
- ❌ API image cannot be reduced to ~800MB as originally planned
- ✅ Runtime separation still works (API doesn't load ML models in memory)
- ✅ Layer caching still provides faster rebuilds
- ✅ Independent scaling still beneficial

### Docker Compose Structure

```yaml
services:
  # Shared environment configuration (DRY principle)
  x-common-env: &common-env
    STORAGE_TYPE: minio
    TEMPORAL_URL: temporal:7233
    WORKER_COUNT: ${WORKER_COUNT:-1}

  # Lightweight API (800MB)
  api:
    build:
      dockerfile: Dockerfile.api
    environment:
      <<: *common-env

  # Full ML Worker (6GB)
  worker:
    build:
      dockerfile: Dockerfile.worker
    environment:
      <<: *common-env
      OPENAI_API_KEY: ${OPENAI_API_KEY}
```

### Build Optimization Techniques

**1. Layer Order Optimization**
```dockerfile
# ✅ CORRECT - Infrequent changes first
RUN apt-get install dependencies    # Cached (rarely changes)
COPY pyproject.toml .               # Cached (deps rarely change)
RUN pip install -e .[api]           # Cached (deps rarely change)
COPY mini_videorag/ .               # Rebuilt (code changes frequently)

# ❌ WRONG - Frequent changes invalidate cache
COPY . .                            # Any file change invalidates
RUN pip install -e .[api]           # Reinstalls on every code change
```

**2. Dependency Splitting (pyproject.toml)**
```toml
[project.optional-dependencies]
api = ["fastapi", "uvicorn"]              # API only
temporal = ["temporalio"]                 # Workflow engine
processors = ["torch", "transformers", ...]  # ML stack
```

**3. Multi-Stage Considerations (Future)**
For further optimization, consider multi-stage builds:
```dockerfile
# Stage 1: Builder (compile wheels, install deps)
FROM python:3.11-slim AS builder
RUN pip install --wheel-dir=/wheels -e .[processors]

# Stage 2: Runtime (copy only wheels)
FROM python:3.11-slim AS runtime
COPY --from=builder /wheels /wheels
RUN pip install --no-index --find-links=/wheels mini-videorag
```

### Size Comparison

| Scenario | API Image | Worker Image | Total | Notes |
|----------|-----------|--------------|-------|-------|
| **Before (Monolithic)** | 6GB | 6GB | 12GB | Same image duplicated |
| **After (YAML Anchors)** | 6GB (shared) | - | 6GB | Single shared image |
| **Current (Split Images)** | 6GB | 6GB | 12GB* | Separate builds, better caching |
| **Future (Lazy Imports)** | 800MB | 6GB | 6.8GB | After import refactor |
| **Future (Multi-Stage)** | 500MB | 5GB | 5.5GB | Advanced optimization |

\* *While disk usage is similar, the split architecture provides operational benefits through independent scaling, better caching, and clear service boundaries*

### Commands

```bash
# Build optimized images
make docker-build-api       # API only (~800MB)
make docker-build-worker    # Worker only (~6GB)
make docker-build-all       # Both images

# Deploy to production
make docker-up              # Start all services
make docker-logs            # Monitor logs
make docker-down            # Stop services
```

### Design Principles

1. **Role-Based Images**: API and Worker have different resource needs
2. **DRY Configuration**: Shared environment variables via YAML anchors
3. **Layer Caching**: Optimize rebuild times with proper layer ordering
4. **Gradual Optimization**: Start simple (split images), add complexity only if needed (multi-stage)
5. **No Breaking Changes**: Existing code works without modification

### Future Optimization: Lazy Imports

To achieve the originally intended ~800MB API image, refactor the import structure:

**Step 1: Make temporal/__init__.py Lazy**

```python
# temporal/__init__.py - BEFORE (current)
from mini_videorag.temporal.api.routes_base import RouteHandler  # Loads FastAPI
from mini_videorag.temporal.activities import ProcessorActivity  # Loads all processors

# temporal/__init__.py - AFTER (lazy)
def get_route_handler():
    """Lazy import for API components."""
    from mini_videorag.temporal.api.routes_base import RouteHandler
    return RouteHandler

def get_processor_activity():
    """Lazy import for worker components."""
    from mini_videorag.temporal.activities import ProcessorActivity
    return ProcessorActivity
```

**Step 2: Make processors/__init__.py Conditional**

```python
# processors/__init__.py - BEFORE (current)
from .music_detection.shazam_music_detection import ShazamMusicDetectionProcessor  # Eager import

# processors/__init__.py - AFTER (conditional)
# Only import when actually creating a processor via factory
# Factory already does lazy imports, but __init__.py forces eager loading
```

**Step 3: Update Dockerfiles After Refactor**

```dockerfile
# Dockerfile.api - Install minimal dependencies
RUN pip install --no-cache-dir -e .[api,temporal]  # ~800MB

# Dockerfile.worker - Install full stack
RUN pip install --no-cache-dir -e .[processors,temporal,api]  # ~6GB
```

**Expected Results After Refactor**:
- API: 800MB (FastAPI + Temporal client only)
- Worker: 6GB (Full ML stack)
- Total: 6.8GB (43% reduction vs current 12GB)

**Effort**: ~4-6 hours to refactor imports + test
**Risk**: Medium (requires testing all import paths)

### When to Optimize Further

Consider the lazy import refactor when:
- Deploying to bandwidth-constrained environments
- Scaling API to 10+ replicas (bandwidth savings add up)
- Container startup time becomes critical (smaller images = faster pulls)
- Cost optimization is a priority (smaller images = less storage/transfer costs)

For most deployments, the current **split image approach with better caching** provides operational benefits even without size reduction.

---

## Key Technologies

- **LlamaIndex**: Vector search and RAG framework
- **LanceDB**: Vector database
- **LiteLLM**: Multi-provider LLM support (100+ providers)
- **OpenAI CLIP**: Image embeddings
- **Pydantic**: Type-safe configuration
- **Ultralytics YOLO**: Object/person detection
- **EasyOCR**: Text extraction
- **Shazam**: Music detection
- **MoviePy**: Video processing
- **Docker**: Optimized multi-image deployment
- **Temporal**: Distributed workflow orchestration

---

## Documentation

- **README.md**: User-facing documentation with examples
- **CLAUDE.md**: This file - developer guide and architecture
- **CONTRIBUTING.md**: Step-by-step guide for contributors
- **tests/TESTING_GUIDE.md**: Comprehensive testing documentation
- **WORKFLOW_GUIDE.md**: DAG workflow detailed guide
- **OUTPUT_SYSTEM.md**: Outputs system documentation
