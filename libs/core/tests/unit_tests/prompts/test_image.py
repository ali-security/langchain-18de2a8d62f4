import json
import tempfile

import pytest

from langchain_core.load import dump, loads
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts.image import ImagePromptTemplate


def test_image_prompt_template_deserializable() -> None:
    """Test that the image prompt template is serializable."""
    loads(
        dump.dumps(
            ChatPromptTemplate.from_messages(
                [("system", [{"type": "image", "image_url": "{img}"}])]
            )
        )
    )


def test_image_prompt_template_deserializable_old() -> None:
    """Test that the image prompt template is serializable."""
    loads(
        json.dumps(
            {
                "lc": 1,
                "type": "constructor",
                "id": ["langchain", "prompts", "chat", "ChatPromptTemplate"],
                "kwargs": {
                    "messages": [
                        {
                            "lc": 1,
                            "type": "constructor",
                            "id": [
                                "langchain",
                                "prompts",
                                "chat",
                                "SystemMessagePromptTemplate",
                            ],
                            "kwargs": {
                                "prompt": [
                                    {
                                        "lc": 1,
                                        "type": "constructor",
                                        "id": [
                                            "langchain",
                                            "prompts",
                                            "prompt",
                                            "PromptTemplate",
                                        ],
                                        "kwargs": {
                                            "template": "Foo",
                                            "input_variables": [],
                                            "template_format": "f-string",
                                            "partial_variables": {},
                                        },
                                    }
                                ]
                            },
                        },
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
                                "prompt": [
                                    {
                                        "lc": 1,
                                        "type": "constructor",
                                        "id": [
                                            "langchain",
                                            "prompts",
                                            "image",
                                            "ImagePromptTemplate",
                                        ],
                                        "kwargs": {
                                            "template": {
                                                "url": "data:image/png;base64,{img}"
                                            },
                                            "input_variables": ["img"],
                                        },
                                    },
                                    {
                                        "lc": 1,
                                        "type": "constructor",
                                        "id": [
                                            "langchain",
                                            "prompts",
                                            "prompt",
                                            "PromptTemplate",
                                        ],
                                        "kwargs": {
                                            "template": "{input}",
                                            "input_variables": ["input"],
                                            "template_format": "f-string",
                                            "partial_variables": {},
                                        },
                                    },
                                ]
                            },
                        },
                    ],
                    "input_variables": ["img", "input"],
                },
            }
        )
    )


def test_image_prompt_template_url() -> None:
    """Test that images can still be specified by url."""
    prompt = ImagePromptTemplate(
        input_variables=["img"], template={"url": "{img}", "detail": "low"}
    )
    assert prompt.format(img="https://www.langchain.com/image.png") == {
        "url": "https://www.langchain.com/image.png",
        "detail": "low",
    }
    with pytest.raises(ValueError, match="Must provide url."):
        ImagePromptTemplate().format()
    with pytest.raises(ValueError, match="url must be a string."):
        ImagePromptTemplate().format(url=["https://www.langchain.com/image.png"])


def test_image_prompt_template_path_not_loaded() -> None:
    """Test that images cannot be loaded from a local file `path`."""
    with tempfile.NamedTemporaryFile(delete=True, suffix=".jpg") as temp_file:
        temp_file.write(b"secret file contents")
        temp_file.flush()

        # Path supplied through a template variable.
        prompt = ImagePromptTemplate(
            input_variables=["file_path"], template={"path": "{file_path}"}
        )
        with pytest.raises(ValueError, match="path"):
            prompt.format(file_path=temp_file.name)
        with pytest.raises(ValueError, match="path"):
            prompt.format_prompt(file_path=temp_file.name)
        with pytest.raises(ValueError, match="path"):
            prompt.invoke({"file_path": temp_file.name})

        # Path hardcoded in the template.
        prompt = ImagePromptTemplate(template={"path": temp_file.name})
        with pytest.raises(ValueError, match="path"):
            prompt.format()

        # Path passed directly as a keyword argument.
        with pytest.raises(ValueError, match="path"):
            ImagePromptTemplate().format(path=temp_file.name)

        # Path passed alongside a url is rejected as well.
        with pytest.raises(ValueError, match="path"):
            ImagePromptTemplate().format(
                url="https://www.langchain.com/image.png", path=temp_file.name
            )


def test_image_prompt_template_deserialized_path_not_loaded() -> None:
    """Test that a deserialized prompt cannot load images from a local file."""
    with tempfile.NamedTemporaryFile(delete=True, suffix=".jpg") as temp_file:
        temp_file.write(b"secret file contents")
        temp_file.flush()

        serialized = json.dumps(
            {
                "lc": 1,
                "type": "constructor",
                "id": ["langchain", "prompts", "chat", "ChatPromptTemplate"],
                "kwargs": {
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
                                "prompt": [
                                    {
                                        "lc": 1,
                                        "type": "constructor",
                                        "id": [
                                            "langchain",
                                            "prompts",
                                            "image",
                                            "ImagePromptTemplate",
                                        ],
                                        "kwargs": {
                                            "template": {"path": temp_file.name},
                                            "input_variables": [],
                                        },
                                    },
                                ]
                            },
                        },
                    ],
                    "input_variables": [],
                },
            }
        )
        prompt = loads(serialized)
        with pytest.raises(ValueError, match="path"):
            prompt.format_messages()
        with pytest.raises(ValueError, match="path"):
            prompt.invoke({})
