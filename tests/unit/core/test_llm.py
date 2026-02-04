"""Tests core LLM abstraction layer."""

import sys
import pytest
from mini_videorag.core.llm import BaseLLM, LLMMessage, LLMResponse


class TestLLMMessage:
    """Test LLMMessage dataclass."""

    def test_initialization(self):
        """Test basic LLMMessage initialization."""
        msg = LLMMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.metadata is None

    def test_initialization_with_metadata(self):
        """Test LLMMessage with metadata."""
        metadata = {"timestamp": 123456}
        msg = LLMMessage(role="system", content="You are helpful", metadata=metadata)
        assert msg.role == "system"
        assert msg.content == "You are helpful"
        assert msg.metadata == metadata


class TestLLMResponse:
    """Test LLMResponse dataclass."""

    def test_initialization_minimal(self):
        """Test LLMResponse with minimal fields."""
        response = LLMResponse(content="Hello world", model="gpt-4")
        assert response.content == "Hello world"
        assert response.model == "gpt-4"
        assert response.usage == {}
        assert response.finish_reason is None
        assert response.metadata == {}

    def test_initialization_complete(self):
        """Test LLMResponse with all fields."""
        usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        metadata = {"provider": "openai"}
        response = LLMResponse(
            content="Answer",
            model="gpt-4",
            usage=usage,
            finish_reason="stop",
            metadata=metadata,
        )
        assert response.content == "Answer"
        assert response.model == "gpt-4"
        assert response.usage == usage
        assert response.finish_reason == "stop"
        assert response.metadata == metadata


class TestBaseLLM:
    """Test BaseLLM abstract class properties and validation."""

    @pytest.fixture
    def concrete_llm(self):
        """Create a minimal concrete LLM implementation."""

        class ConcreteLLM(BaseLLM):
            def generate(self, messages, temperature=0.1, max_tokens=None, **kwargs):
                return LLMResponse(content="test", model="test-model")

            def generate_stream(self, messages, temperature=0.1, max_tokens=None, **kwargs):
                yield "test"

            def embed(self, text):
                return [0.1, 0.2, 0.3]

            @property
            def model_name(self):
                return "test-model"

        return ConcreteLLM()

    def test_default_properties(self, concrete_llm):
        """Test default property values."""
        assert concrete_llm.supports_streaming is True
        assert concrete_llm.supports_embeddings is False
        assert concrete_llm.max_context_length == 4096
        assert concrete_llm.model_name == "test-model"

    def test_count_tokens_approximation(self, concrete_llm, monkeypatch):
        """Test token counting approximation."""
        monkeypatch.setitem(sys.modules, "litellm", None)
        # Default implementation: ~4 chars per token
        text = "a" * 400  # 400 characters
        tokens = concrete_llm.count_tokens(text)
        assert tokens == 100

    def test_validate_messages_empty_list_raises(self, concrete_llm):
        """Test validation fails on empty messages."""
        with pytest.raises(ValueError, match="Messages list cannot be empty"):
            concrete_llm.validate_messages([])

    def test_validate_messages_invalid_role_raises(self, concrete_llm):
        """Test validation fails on invalid role."""
        messages = [LLMMessage(role="invalid", content="Hello")]
        with pytest.raises(ValueError, match="Invalid role: invalid"):
            concrete_llm.validate_messages(messages)

    def test_validate_messages_empty_content_raises(self, concrete_llm):
        """Test validation fails on empty content."""
        messages = [LLMMessage(role="user", content="")]
        with pytest.raises(ValueError, match="Message content cannot be empty"):
            concrete_llm.validate_messages(messages)

    def test_validate_messages_whitespace_only_content_raises(self, concrete_llm):
        """Test validation fails on whitespace-only content."""
        messages = [LLMMessage(role="user", content="   ")]
        with pytest.raises(ValueError, match="Message content cannot be empty"):
            concrete_llm.validate_messages(messages)

    def test_validate_messages_valid(self, concrete_llm):
        """Test validation passes on valid messages."""
        messages = [
            LLMMessage(role="system", content="You are helpful"),
            LLMMessage(role="user", content="Hello"),
            LLMMessage(role="assistant", content="Hi there"),
        ]
        assert concrete_llm.validate_messages(messages) is True

    def test_embed_not_implemented_by_default(self):
        """Test embed raises NotImplementedError by default."""

        class MinimalLLM(BaseLLM):
            def generate(self, messages, temperature=0.1, max_tokens=None, **kwargs):
                return LLMResponse(content="test", model="test")

            def generate_stream(self, messages, temperature=0.1, max_tokens=None, **kwargs):
                yield "test"

            def embed(self, text):
                # Call parent's implementation which raises NotImplementedError
                return super().embed(text)

            @property
            def model_name(self):
                return "minimal-model"

        llm = MinimalLLM()
        with pytest.raises(NotImplementedError, match="MinimalLLM does not support embeddings"):
            llm.embed("test text")

    def test_custom_properties(self):
        """Test LLM with custom property overrides."""

        class CustomLLM(BaseLLM):
            def generate(self, messages, temperature=0.1, max_tokens=None, **kwargs):
                return LLMResponse(content="test", model="custom")

            def generate_stream(self, messages, temperature=0.1, max_tokens=None, **kwargs):
                yield "test"

            @property
            def model_name(self):
                return "custom-model"

            @property
            def supports_streaming(self):
                return False

            @property
            def supports_embeddings(self):
                return True

            @property
            def max_context_length(self):
                return 128000

            def embed(self, text):
                return [0.5] * 1536

        llm = CustomLLM()
        assert llm.supports_streaming is False
        assert llm.supports_embeddings is True
        assert llm.max_context_length == 128000
        assert len(llm.embed("test")) == 1536
