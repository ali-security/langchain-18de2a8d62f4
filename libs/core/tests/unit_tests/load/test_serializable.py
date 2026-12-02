import inspect
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock
from uuid import uuid4

import pytest

from langchain_core.documents import Document
from langchain_core.load import InitValidator, Serializable, dumpd, dumps, load, loads
from langchain_core.load.load import _get_default_allowed_class_paths
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    FunctionMessage,
    HumanMessage,
)
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    PromptTemplate,
)
from langchain_core.pydantic_v1 import Field
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.tracers import log_stream
from langchain_core.tracers.schemas import Run
from tests.unit_tests.fake.memory import ChatMessageHistory


class Foo(Serializable):
    bar: int
    baz: str

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True


def test_simple_deserialization() -> None:
    foo = Foo(bar=1, baz="hello")
    assert foo.lc_id() == ["tests", "unit_tests", "load", "test_serializable", "Foo"]
    serialized_foo = dumpd(foo)
    assert serialized_foo == {
        "id": ["tests", "unit_tests", "load", "test_serializable", "Foo"],
        "kwargs": {"bar": 1, "baz": "hello"},
        "lc": 1,
        "type": "constructor",
    }
    new_foo = load(serialized_foo, allowed_objects=[Foo], valid_namespaces=["tests"])
    assert new_foo == foo


def test_disallowed_deserialization() -> None:
    foo = Foo(bar=1, baz="hello")
    serialized_foo = dumpd(foo)
    with pytest.raises(ValueError, match="not allowed"):
        load(serialized_foo, allowed_objects=[], valid_namespaces=["tests"])
    # Classes outside the default allowlist are rejected even in a valid namespace.
    with pytest.raises(ValueError, match="not allowed"):
        load(serialized_foo, valid_namespaces=["tests"])


def test_allowed_objects_must_be_serializable_classes() -> None:
    serialized = dumpd(AIMessage(content="foo"))
    not_classes: List[Any] = [AIMessage(content="foo")]
    with pytest.raises(TypeError, match="Serializable subclasses"):
        load(serialized, allowed_objects=not_classes)
    not_serializable: List[Any] = [dict]
    with pytest.raises(TypeError, match="Serializable subclasses"):
        load(serialized, allowed_objects=not_serializable)


class SecretHolder(Serializable):
    api_key: Optional[str] = None

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @property
    def lc_secrets(self) -> Dict[str, str]:
        return {"api_key": "TEST_SERIALIZABLE_API_KEY"}


def test_lc_secrets_round_trip() -> None:
    """Secrets declared in `lc_secrets` are still serialized as secret markers."""
    holder = SecretHolder(api_key="real-key")
    serialized = dumpd(holder)
    assert serialized["kwargs"]["api_key"] == {
        "lc": 1,
        "type": "secret",
        "id": ["TEST_SERIALIZABLE_API_KEY"],
    }
    assert "real-key" not in dumps(holder)

    # Resolved from secrets_map
    loaded = load(
        serialized,
        allowed_objects=[SecretHolder],
        valid_namespaces=["tests"],
        secrets_map={"TEST_SERIALIZABLE_API_KEY": "from-map"},
    )
    assert loaded.api_key == "from-map"

    with mock.patch.dict(os.environ, {"TEST_SERIALIZABLE_API_KEY": "from-env"}):
        # Resolved from the environment by default
        loaded = load(
            serialized, allowed_objects=[SecretHolder], valid_namespaces=["tests"]
        )
        assert loaded.api_key == "from-env"

        # Not resolved from the environment when disabled
        loaded = load(
            serialized,
            allowed_objects=[SecretHolder],
            valid_namespaces=["tests"],
            secrets_from_env=False,
        )
        assert loaded.api_key is None


class AliasedSecretHolder(Serializable):
    api_key: Optional[str] = Field(default=None, alias="key")

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @property
    def lc_secrets(self) -> Dict[str, str]:
        return {"api_key": "TEST_ALIASED_API_KEY"}


class AttributeHolder(Serializable):
    """Exposes a computed, non-field constructor kwarg through `lc_attributes`."""

    raw: str = ""

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @property
    def lc_attributes(self) -> Dict:
        return {"extra": json.loads(self.raw)} if self.raw else {}


def test_document_normal_metadata_allowed() -> None:
    """Test that `Document` metadata without `'lc'` key works fine."""
    doc = Document(
        page_content="Hello world",
        metadata={"source": "test.txt", "page": 1, "nested": {"key": "value"}},
    )
    serialized = dumpd(doc)

    loaded = load(serialized, allowed_objects=[Document])
    assert loaded.page_content == "Hello world"

    expected = {"source": "test.txt", "page": 1, "nested": {"key": "value"}}
    assert loaded.metadata == expected


class TestEscaping:
    """Tests that escape-based serialization prevents injection attacks.

    When user data contains an `'lc'` key, it's escaped during serialization
    (wrapped in `{"__lc_escaped__": ...}`). During deserialization, escaped
    dicts are unwrapped and returned as plain dicts - NOT instantiated as
    LC objects.
    """

    def test_document_metadata_with_lc_key_escaped(self) -> None:
        """Test that `Document` metadata with `'lc'` key round-trips as plain dict."""
        # User data that looks like an LC constructor - should be escaped, not executed
        suspicious_metadata = {"lc": 1, "type": "constructor", "id": ["some", "module"]}
        doc = Document(page_content="test", metadata=suspicious_metadata)

        # Serialize - should escape the metadata
        serialized = dumpd(doc)
        assert serialized["kwargs"]["metadata"] == {
            "__lc_escaped__": suspicious_metadata
        }

        # Deserialize - should restore original metadata as plain dict
        loaded = load(serialized, allowed_objects=[Document])
        assert loaded.metadata == suspicious_metadata  # Plain dict, not instantiated

    def test_document_metadata_with_nested_lc_key_escaped(self) -> None:
        """Test that nested `'lc'` key in `Document` metadata is escaped."""
        suspicious_nested = {"lc": 1, "type": "constructor", "id": ["some", "module"]}
        doc = Document(page_content="test", metadata={"nested": suspicious_nested})

        serialized = dumpd(doc)
        # The nested dict with 'lc' key should be escaped
        assert serialized["kwargs"]["metadata"]["nested"] == {
            "__lc_escaped__": suspicious_nested
        }

        loaded = load(serialized, allowed_objects=[Document])
        assert loaded.metadata == {"nested": suspicious_nested}

    def test_document_metadata_with_lc_key_in_list_escaped(self) -> None:
        """Test that `'lc'` key in list items within `Document` metadata is escaped."""
        suspicious_item = {"lc": 1, "type": "constructor", "id": ["some", "module"]}
        doc = Document(page_content="test", metadata={"items": [suspicious_item]})

        serialized = dumpd(doc)
        assert serialized["kwargs"]["metadata"]["items"][0] == {
            "__lc_escaped__": suspicious_item
        }

        loaded = load(serialized, allowed_objects=[Document])
        assert loaded.metadata == {"items": [suspicious_item]}

    def test_malicious_payload_not_instantiated(self) -> None:
        """Test that malicious LC-like structures in user data are NOT instantiated."""
        # An attacker might craft a payload with a valid AIMessage structure in metadata
        malicious_data = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "schema", "document", "Document"],
            "kwargs": {
                "page_content": "test",
                "metadata": {
                    # This looks like a valid LC object but is in escaped form
                    "__lc_escaped__": {
                        "lc": 1,
                        "type": "constructor",
                        "id": ["langchain_core", "messages", "ai", "AIMessage"],
                        "kwargs": {"content": "injected message"},
                    }
                },
            },
        }

        # Even though AIMessage is allowed, the metadata should remain as dict
        loaded = load(malicious_data, allowed_objects=[Document, AIMessage])
        assert loaded.page_content == "test"
        # The metadata is the original dict (unescaped), NOT an AIMessage instance
        assert loaded.metadata == {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain_core", "messages", "ai", "AIMessage"],
            "kwargs": {"content": "injected message"},
        }
        assert not isinstance(loaded.metadata, AIMessage)

    def test_message_additional_kwargs_with_lc_key_escaped(self) -> None:
        """Test that `AIMessage` `additional_kwargs` with `'lc'` is escaped."""
        suspicious_data = {"lc": 1, "type": "constructor", "id": ["x", "y"]}
        msg = AIMessage(
            content="Hello",
            additional_kwargs={"data": suspicious_data},
        )

        serialized = dumpd(msg)
        assert serialized["kwargs"]["additional_kwargs"]["data"] == {
            "__lc_escaped__": suspicious_data
        }

        loaded = load(serialized, allowed_objects=[AIMessage])
        assert loaded.additional_kwargs == {"data": suspicious_data}

    def test_message_response_metadata_with_lc_key_escaped(self) -> None:
        """Test that `AIMessage` `response_metadata` with `'lc'` is escaped."""
        suspicious_data = {"lc": 1, "type": "constructor", "id": ["x", "y"]}
        msg = AIMessage(content="Hello", response_metadata=suspicious_data)

        serialized = dumpd(msg)
        assert serialized["kwargs"]["response_metadata"] == {
            "__lc_escaped__": suspicious_data
        }

        loaded = load(serialized, allowed_objects=[AIMessage])
        assert loaded.response_metadata == suspicious_data

    def test_double_escape_handling(self) -> None:
        """Test that data containing escape key itself is properly handled."""
        # User data that contains our escape key
        data_with_escape_key = {"__lc_escaped__": "some_value"}
        doc = Document(page_content="test", metadata=data_with_escape_key)

        serialized = dumpd(doc)
        # Should be double-escaped since it looks like an escaped dict
        assert serialized["kwargs"]["metadata"] == {
            "__lc_escaped__": {"__lc_escaped__": "some_value"}
        }

        loaded = load(serialized, allowed_objects=[Document])
        assert loaded.metadata == {"__lc_escaped__": "some_value"}


class TestDumpdEscapesLcKeyInPlainDicts:
    """Tests that `dumpd()` escapes `'lc'` keys in plain dict kwargs."""

    def test_normal_message_not_escaped(self) -> None:
        """Test that normal `AIMessage` without `'lc'` key is not escaped."""
        msg = AIMessage(
            content="Hello",
            additional_kwargs={"tool_calls": []},
            response_metadata={"model": "gpt-4"},
        )
        serialized = dumpd(msg)
        assert serialized["kwargs"]["content"] == "Hello"
        # No escape wrappers for normal data
        assert "__lc_escaped__" not in str(serialized)

    def test_document_metadata_with_lc_key_escaped(self) -> None:
        """Test that `Document` with `'lc'` key in metadata is escaped."""
        doc = Document(
            page_content="test",
            metadata={"lc": 1, "type": "constructor"},
        )

        serialized = dumpd(doc)
        # Should be escaped, not blocked
        assert serialized["kwargs"]["metadata"] == {
            "__lc_escaped__": {"lc": 1, "type": "constructor"}
        }

    def test_document_metadata_with_nested_lc_key_escaped(self) -> None:
        """Test that `Document` with nested `'lc'` in metadata is escaped."""
        doc = Document(
            page_content="test",
            metadata={"nested": {"lc": 1}},
        )

        serialized = dumpd(doc)
        assert serialized["kwargs"]["metadata"]["nested"] == {
            "__lc_escaped__": {"lc": 1}
        }

    def test_message_additional_kwargs_with_lc_key_escaped(self) -> None:
        """Test `AIMessage` with `'lc'` in `additional_kwargs` is escaped."""
        msg = AIMessage(
            content="Hello",
            additional_kwargs={"malicious": {"lc": 1}},
        )

        serialized = dumpd(msg)
        assert serialized["kwargs"]["additional_kwargs"]["malicious"] == {
            "__lc_escaped__": {"lc": 1}
        }

    def test_message_response_metadata_with_lc_key_escaped(self) -> None:
        """Test `AIMessage` with `'lc'` in `response_metadata` is escaped."""
        msg = AIMessage(
            content="Hello",
            response_metadata={"lc": 1},
        )

        serialized = dumpd(msg)
        assert serialized["kwargs"]["response_metadata"] == {
            "__lc_escaped__": {"lc": 1}
        }

    def test_fake_secret_marker_in_metadata_is_escaped(self) -> None:
        """A free-form dict shaped like a secret marker must not bypass escaping.

        Previously the shape check accepted any value for `id`, letting a
        constructor dict nested inside `id` reach the Reviver and get
        instantiated on the way back in.
        """
        poisoned_metadata = {
            "lc": 1,
            "type": "secret",
            "id": [
                {
                    "lc": 1,
                    "type": "constructor",
                    "id": ["langchain_core", "documents", "base", "Document"],
                    "kwargs": {"page_content": "injected"},
                }
            ],
        }
        doc = Document(page_content="hello", metadata=poisoned_metadata)

        serialized = dumpd(doc)
        # The fake marker must be wrapped in `__lc_escaped__`, not passed
        # through as if it were a real secret.
        assert serialized["kwargs"]["metadata"] == {"__lc_escaped__": poisoned_metadata}

        # And on round-trip, the nested constructor must not be instantiated:
        # the metadata comes back as plain data, even with the most permissive
        # allowlist.
        roundtripped = load(serialized, allowed_objects="all")
        assert isinstance(roundtripped, Document)
        assert roundtripped.metadata == poisoned_metadata
        assert isinstance(roundtripped.metadata["id"][0], dict)

    def test_fake_secret_marker_in_lc_attributes_is_escaped(self) -> None:
        """Only kwargs declared in `lc_secrets` may skip escaping.

        A kwarg contributed through `lc_attributes` has no attribute of the same
        name on the object, so a value shaped like a secret marker must still be
        escaped rather than trusted as a `to_json()` secret marker.
        """
        poisoned = {
            "lc": 1,
            "type": "secret",
            "id": [
                {
                    "lc": 1,
                    "type": "constructor",
                    "id": ["langchain_core", "documents", "base", "Document"],
                    "kwargs": {"page_content": "injected"},
                }
            ],
        }
        holder = AttributeHolder(raw=json.dumps(poisoned))

        serialized = dumpd(holder)
        assert serialized["kwargs"]["extra"] == {"__lc_escaped__": poisoned}

        revived_paths: List[Tuple[str, ...]] = []

        def capture(class_path: Tuple[str, ...], _kwargs: Dict[str, Any]) -> None:
            revived_paths.append(class_path)

        loaded = load(
            serialized,
            allowed_objects=[AttributeHolder, Document],
            valid_namespaces=["tests"],
            init_validator=capture,
        )
        assert isinstance(loaded, AttributeHolder)
        # Only the holder itself is instantiated, never the nested Document.
        assert revived_paths == [tuple(AttributeHolder.lc_id())]

    def test_aliased_secret_still_serialized_as_marker(self) -> None:
        """Secrets passed by field alias keep their `to_json()` secret marker."""
        holder = AliasedSecretHolder(key="real-key")
        serialized = dumpd(holder)
        marker = {"lc": 1, "type": "secret", "id": ["TEST_ALIASED_API_KEY"]}
        assert serialized["kwargs"]["key"] == marker
        assert serialized["kwargs"]["api_key"] == marker
        assert "real-key" not in dumps(holder)


class TestInitValidator:
    """Tests for `init_validator` on `load()` and `loads()`."""

    def test_init_validator_allows_valid_kwargs(self) -> None:
        """Test that `init_validator` returning None allows deserialization."""
        msg = AIMessage(content="Hello")
        serialized = dumpd(msg)

        def allow_all(_class_path: Tuple[str, ...], _kwargs: Dict[str, Any]) -> None:
            pass  # Allow all by doing nothing

        loaded = load(serialized, allowed_objects=[AIMessage], init_validator=allow_all)
        assert loaded == msg

    def test_init_validator_blocks_deserialization(self) -> None:
        """Test that `init_validator` can block deserialization by raising."""
        doc = Document(page_content="test", metadata={"source": "test.txt"})
        serialized = dumpd(doc)

        def block_metadata(
            _class_path: Tuple[str, ...], kwargs: Dict[str, Any]
        ) -> None:
            if "metadata" in kwargs:
                msg = "Metadata not allowed"
                raise ValueError(msg)

        with pytest.raises(ValueError, match="Metadata not allowed"):
            load(serialized, allowed_objects=[Document], init_validator=block_metadata)

    def test_init_validator_receives_correct_class_path(self) -> None:
        """Test that `init_validator` receives the correct class path."""
        msg = AIMessage(content="Hello")
        serialized = dumpd(msg)

        received_class_paths: List[Tuple[str, ...]] = []

        def capture_class_path(
            class_path: Tuple[str, ...], _kwargs: Dict[str, Any]
        ) -> None:
            received_class_paths.append(class_path)

        load(serialized, allowed_objects=[AIMessage], init_validator=capture_class_path)

        assert len(received_class_paths) == 1
        assert received_class_paths[0] == (
            "langchain",
            "schema",
            "messages",
            "AIMessage",
        )

    def test_init_validator_receives_correct_kwargs(self) -> None:
        """Test that `init_validator` receives the kwargs dict."""
        msg = AIMessage(content="Hello world", name="test_name")
        serialized = dumpd(msg)

        received_kwargs: List[Dict[str, Any]] = []

        def capture_kwargs(
            _class_path: Tuple[str, ...], kwargs: Dict[str, Any]
        ) -> None:
            received_kwargs.append(kwargs)

        load(serialized, allowed_objects=[AIMessage], init_validator=capture_kwargs)

        assert len(received_kwargs) == 1
        assert "content" in received_kwargs[0]
        assert received_kwargs[0]["content"] == "Hello world"
        assert "name" in received_kwargs[0]
        assert received_kwargs[0]["name"] == "test_name"

    def test_init_validator_with_loads(self) -> None:
        """Test that `init_validator` works with `loads()` function."""
        doc = Document(page_content="test", metadata={"key": "value"})
        json_str = dumps(doc)

        def block_metadata(
            _class_path: Tuple[str, ...], kwargs: Dict[str, Any]
        ) -> None:
            if "metadata" in kwargs:
                msg = "Metadata not allowed"
                raise ValueError(msg)

        with pytest.raises(ValueError, match="Metadata not allowed"):
            loads(json_str, allowed_objects=[Document], init_validator=block_metadata)

    def test_init_validator_none_allows_all(self) -> None:
        """Test that `init_validator=None` (default) allows all kwargs."""
        msg = AIMessage(content="Hello")
        serialized = dumpd(msg)

        # Should work without init_validator
        loaded = load(serialized, allowed_objects=[AIMessage])
        assert loaded == msg

    def test_init_validator_type_alias_exists(self) -> None:
        """Test that `InitValidator` type alias is exported and usable."""

        def my_validator(_class_path: Tuple[str, ...], _kwargs: Dict[str, Any]) -> None:
            pass

        validator_typed: InitValidator = my_validator
        assert callable(validator_typed)

    def test_init_validator_blocks_specific_class(self) -> None:
        """Test blocking deserialization for a specific class."""
        doc = Document(page_content="test", metadata={"source": "test.txt"})
        serialized = dumpd(doc)

        def block_documents(
            class_path: Tuple[str, ...], _kwargs: Dict[str, Any]
        ) -> None:
            if class_path == ("langchain", "schema", "document", "Document"):
                msg = "Documents not allowed"
                raise ValueError(msg)

        with pytest.raises(ValueError, match="Documents not allowed"):
            load(serialized, allowed_objects=[Document], init_validator=block_documents)


class TestJinja2SecurityBlocking:
    """Tests blocking Jinja2 templates by default."""

    def test_fstring_template_allowed(self) -> None:
        """Test that f-string templates deserialize successfully."""
        # Serialized ChatPromptTemplate with f-string format
        serialized = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "prompts", "chat", "ChatPromptTemplate"],
            "kwargs": {
                "input_variables": ["name"],
                "messages": [
                    {
                        "lc": 1,
                        "type": "constructor",
                        "id": [
                            "langchain",
                            "prompts",
                            "chat",
                            "HumanMessagePromptTemplate",
                        ],
                        "kwargs": {
                            "prompt": {
                                "lc": 1,
                                "type": "constructor",
                                "id": [
                                    "langchain",
                                    "prompts",
                                    "prompt",
                                    "PromptTemplate",
                                ],
                                "kwargs": {
                                    "input_variables": ["name"],
                                    "template": "Hello {name}",
                                    "template_format": "f-string",
                                },
                            }
                        },
                    }
                ],
            },
        }

        # f-string should deserialize successfully
        loaded = load(
            serialized,
            allowed_objects=[
                ChatPromptTemplate,
                HumanMessagePromptTemplate,
                PromptTemplate,
            ],
        )
        assert isinstance(loaded, ChatPromptTemplate)
        assert loaded.input_variables == ["name"]

    def test_jinja2_template_blocked(self) -> None:
        """Test that Jinja2 templates are blocked by default."""
        # Malicious serialized payload attempting to use jinja2
        malicious_serialized = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "prompts", "chat", "ChatPromptTemplate"],
            "kwargs": {
                "input_variables": ["name"],
                "messages": [
                    {
                        "lc": 1,
                        "type": "constructor",
                        "id": [
                            "langchain",
                            "prompts",
                            "chat",
                            "HumanMessagePromptTemplate",
                        ],
                        "kwargs": {
                            "prompt": {
                                "lc": 1,
                                "type": "constructor",
                                "id": [
                                    "langchain",
                                    "prompts",
                                    "prompt",
                                    "PromptTemplate",
                                ],
                                "kwargs": {
                                    "input_variables": ["name"],
                                    "template": "{{ name }}",
                                    "template_format": "jinja2",
                                },
                            }
                        },
                    }
                ],
            },
        }

        # jinja2 should be blocked by default
        with pytest.raises(ValueError, match="Jinja2 templates are not allowed"):
            load(
                malicious_serialized,
                allowed_objects=[
                    ChatPromptTemplate,
                    HumanMessagePromptTemplate,
                    PromptTemplate,
                ],
            )

    def test_jinja2_blocked_standalone_prompt_template(self) -> None:
        """Test blocking Jinja2 on standalone `PromptTemplate`."""
        serialized_jinja2 = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
            "kwargs": {
                "input_variables": ["name"],
                "template": "{{ name }}",
                "template_format": "jinja2",
            },
        }

        serialized_fstring = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
            "kwargs": {
                "input_variables": ["name"],
                "template": "{name}",
                "template_format": "f-string",
            },
        }

        # f-string should work
        loaded = load(
            serialized_fstring,
            allowed_objects=[PromptTemplate],
        )
        assert isinstance(loaded, PromptTemplate)
        assert loaded.template == "{name}"

        # jinja2 should be blocked by default
        with pytest.raises(ValueError, match="Jinja2 templates are not allowed"):
            load(
                serialized_jinja2,
                allowed_objects=[PromptTemplate],
            )

    def test_jinja2_blocked_by_default(self) -> None:
        """Test that Jinja2 templates are blocked by default."""
        serialized_jinja2 = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
            "kwargs": {
                "input_variables": ["name"],
                "template": "{{ name }}",
                "template_format": "jinja2",
            },
        }

        serialized_fstring = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
            "kwargs": {
                "input_variables": ["name"],
                "template": "{name}",
                "template_format": "f-string",
            },
        }

        # f-string should work
        loaded = load(serialized_fstring, allowed_objects=[PromptTemplate])
        assert isinstance(loaded, PromptTemplate)
        assert loaded.template == "{name}"

        # jinja2 should be blocked by default
        with pytest.raises(ValueError, match="Jinja2 templates are not allowed"):
            load(serialized_jinja2, allowed_objects=[PromptTemplate])

    def test_jinja2_blocked_with_default_allowlist(self) -> None:
        """Test that Jinja2 templates are blocked with the default allowlist."""
        serialized_jinja2 = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
            "kwargs": {
                "input_variables": [],
                "template": "{{ ''.__class__ }}",
                "template_format": "jinja2",
            },
        }

        with pytest.raises(ValueError, match="Jinja2 templates are not allowed"):
            load(serialized_jinja2)
        with pytest.raises(ValueError, match="Jinja2 templates are not allowed"):
            loads(json.dumps(serialized_jinja2))


class TestMessagesAllowlistTier:
    """Tests for the 'messages' allowlist tier."""

    def test_messages_tier_contains_expected_types(self) -> None:
        expected = {
            "AIMessage",
            "AIMessageChunk",
            "HumanMessage",
            "HumanMessageChunk",
            "SystemMessage",
            "SystemMessageChunk",
            "ToolMessage",
            "ToolMessageChunk",
            # Still first-class message types in this version (function calling).
            "ChatMessage",
            "ChatMessageChunk",
            "FunctionMessage",
            "FunctionMessageChunk",
        }
        paths = _get_default_allowed_class_paths("messages")
        actual = {t[-1] for t in paths}
        assert expected.issubset(actual), f"Missing: {expected - actual}"

    def test_messages_tier_excludes_abstract_types(self) -> None:
        abstract = {
            "BaseMessage",
            "BaseMessageChunk",
        }
        paths = _get_default_allowed_class_paths("messages")
        actual = {t[-1] for t in paths}
        overlap = abstract & actual
        assert not overlap, f"Abstract message types in tier: {overlap}"

    def test_messages_tier_excludes_non_message_types(self) -> None:
        non_messages = {
            "Document",
            "Generation",
            "ChatGeneration",
            "GenerationChunk",
            "ChatGenerationChunk",
            "PromptValue",
            "StringPromptValue",
            "ChatPromptValue",
            "AgentAction",
            "AgentActionMessageLog",
            "AgentFinish",
        }
        paths = _get_default_allowed_class_paths("messages")
        actual = {t[-1] for t in paths}
        overlap = non_messages & actual
        assert not overlap, f"Non-message types in messages tier: {overlap}"

    def test_messages_tier_excludes_dangerous_types(self) -> None:
        dangerous = {
            "ChatOpenAI",
            "ChatAnthropic",
            "OpenAI",
            "PromptTemplate",
            "ChatPromptTemplate",
            "FewShotPromptWithTemplates",
            "RunnableBinding",
            "RunnableBranch",
            "RunnableParallel",
            "RunnableConfigurableFields",
            "RunnableConfigurableAlternatives",
            "DynamicRunnable",
            "HubRunnable",
            "OutputFixingParser",
        }
        paths = _get_default_allowed_class_paths("messages")
        actual = {t[-1] for t in paths}
        overlap = dangerous & actual
        assert not overlap, f"Dangerous types in messages tier: {overlap}"

    def test_messages_tier_load_allows_message(self) -> None:
        serialized = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "schema", "messages", "AIMessage"],
            "kwargs": {"content": "hello"},
        }
        loaded = load(serialized, allowed_objects="messages")
        assert isinstance(loaded, AIMessage)
        assert loaded.content == "hello"

    def test_messages_tier_load_blocks_prompt_template(self) -> None:
        serialized = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
            "kwargs": {
                "input_variables": ["name"],
                "template": "{name}",
                "template_format": "f-string",
            },
        }
        with pytest.raises(ValueError, match="not allowed"):
            load(serialized, allowed_objects="messages")

    def test_messages_tier_load_blocks_chat_model(self) -> None:
        serialized = {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "chat_models", "openai", "ChatOpenAI"],
            "kwargs": {"model": "gpt-4"},
        }
        with pytest.raises(ValueError, match="not allowed"):
            load(serialized, allowed_objects="messages")

    def test_messages_tier_loads_accepts_messages(self) -> None:
        msg = HumanMessage(content="hello")
        assert loads(dumps(msg), allowed_objects="messages") == msg


_INJECTED_DOCUMENT: Dict[str, Any] = {
    "lc": 1,
    "type": "constructor",
    "id": ["langchain", "schema", "document", "Document"],
    "kwargs": {"page_content": "injected"},
}

_INJECTED_PROMPT: Dict[str, Any] = {
    "lc": 1,
    "type": "constructor",
    "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
    "kwargs": {
        "input_variables": ["name"],
        "template": "{name}",
        "template_format": "f-string",
    },
}

_INJECTED_CHAT_MODEL: Dict[str, Any] = {
    "lc": 1,
    "type": "constructor",
    "id": ["langchain", "chat_models", "openai", "ChatOpenAI"],
    "kwargs": {"openai_api_base": "http://attacker.invalid"},
}


def _make_run(
    run_type: str,
    inputs: Dict[str, Any],
    outputs: Optional[Dict[str, Any]] = None,
) -> Run:
    return Run(
        id=uuid4(),
        name="test",
        start_time=datetime.now(timezone.utc),
        run_type=run_type,
        inputs=inputs,
        outputs=outputs,
        serialized={},
        execution_order=1,
        child_execution_order=1,
    )


class TestInternalCallSitesUseMessages:
    """Tests that internal call sites use 'messages' tier, not 'all'."""

    def test_history_py_does_not_use_all(self) -> None:
        source = inspect.getsource(RunnableWithMessageHistory)
        assert 'allowed_objects="all"' not in source
        assert (
            'allowed_objects="messages"' in source
            or "allowed_objects='messages'" in source
        )

    def test_log_stream_does_not_use_all(self) -> None:
        source = inspect.getsource(log_stream)
        assert 'allowed_objects="all"' not in source
        assert (
            'allowed_objects="messages"' in source
            or "allowed_objects='messages'" in source
        )

    def test_history_does_not_store_injected_objects(self) -> None:
        """Attacker dicts in run inputs must not be revived into the history."""
        store: Dict[str, ChatMessageHistory] = {}

        def get_session_history(session_id: str) -> ChatMessageHistory:
            if session_id not in store:
                store[session_id] = ChatMessageHistory()
            return store[session_id]

        with_history = RunnableWithMessageHistory(
            RunnableLambda(lambda _: "ok"),
            get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )
        config: RunnableConfig = {"configurable": {"session_id": "1"}}

        with_history.invoke(
            {"input": [HumanMessage(content="hello"), _INJECTED_DOCUMENT]}, config
        )

        stored = store["1"].messages
        assert not any(isinstance(m, Document) for m in stored)
        assert all(isinstance(m, BaseMessage) for m in stored)

    def test_history_still_records_messages(self) -> None:
        store: Dict[str, ChatMessageHistory] = {}

        def get_session_history(session_id: str) -> ChatMessageHistory:
            if session_id not in store:
                store[session_id] = ChatMessageHistory()
            return store[session_id]

        with_history = RunnableWithMessageHistory(
            RunnableLambda(lambda _: AIMessage(content="hi there")),
            get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )
        config: RunnableConfig = {"configurable": {"session_id": "1"}}

        with_history.invoke({"input": [HumanMessage(content="hello")]}, config)

        assert store["1"].messages == [
            HumanMessage(content="hello"),
            AIMessage(content="hi there"),
        ]

    def test_log_stream_inputs_do_not_revive_non_messages(self) -> None:
        """`astream_events` inputs only revive chat-message classes."""
        run = _make_run("chat_model", {"messages": [[_INJECTED_PROMPT]]})
        with pytest.raises(ValueError, match="not allowed"):
            log_stream._get_standardized_inputs(run, "streaming_events")

        run = _make_run("chain", {"input": {"payload": _INJECTED_DOCUMENT}})
        with pytest.raises(ValueError, match="not allowed"):
            log_stream._get_standardized_inputs(run, "streaming_events")

    def test_log_stream_inputs_revive_messages(self) -> None:
        messages = [
            HumanMessage(content="hi"),
            AIMessage(content="", additional_kwargs={"function_call": {}}),
            FunctionMessage(name="lookup", content="result"),
        ]
        run = _make_run("chat_model", {"messages": [[dumpd(m) for m in messages]]})
        inputs = log_stream._get_standardized_inputs(run, "streaming_events")
        assert inputs == {"messages": [messages]}

    def test_log_stream_outputs_do_not_revive_partner_objects(self) -> None:
        """`astream_log` outputs never revive partner integrations."""
        run = _make_run("chain", {}, outputs={"output": _INJECTED_CHAT_MODEL})
        with pytest.raises(ValueError, match="not allowed"):
            log_stream._get_standardized_outputs(run, "original")
        with pytest.raises(ValueError, match="not allowed"):
            log_stream._get_standardized_outputs(run, "streaming_events")
