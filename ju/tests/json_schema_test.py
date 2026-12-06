"""Tests for ``ju.json_schema.json_schema_to_signature`` honoring ``required``."""

from collections import UserString
from inspect import Parameter

import pytest

from ju.json_schema import json_schema_to_signature


def _defaults(sig):
    return {name: p.default for name, p in sig.parameters.items()}


def test_properties_branch_empty_required_means_all_optional():
    """Issue i2mint/ju#9: ``required: []`` must not yield required parameters."""
    schema = {
        "type": "object",
        "properties": {"first": {"type": "integer"}, "role": {"type": "string"}},
        "required": [],
    }
    sig = json_schema_to_signature(schema)
    assert _defaults(sig) == {"first": None, "role": None}
    sig.bind()  # no required argument


def test_properties_branch_missing_required_key_means_nothing_is_required():
    """JSON Schema: no ``required`` key means nothing is required (i2mint/ju#12)."""
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer", "default": 5},
            "c": {"type": "integer"},
        },
    }
    sig = json_schema_to_signature(schema)
    assert list(sig.parameters) == ["a", "b", "c"]  # schema order: nothing is reordered
    assert _defaults(sig) == {"a": None, "b": 5, "c": None}
    sig.bind()  # nothing required
    assert sig.bind(1, 2).arguments == {"a": 1, "b": 2}


def test_a_missing_required_key_is_the_same_signature_as_an_empty_one():
    properties = {"a": {"type": "string"}, "b": {"type": "integer", "default": 3}}
    assert str(json_schema_to_signature({"properties": properties})) == str(
        json_schema_to_signature({"properties": properties, "required": []})
    )


def test_listing_the_required_names_keeps_the_old_signature():
    """The migration: what the missing-key schema used to give, say it with ``required``."""
    properties = {"a": {"type": "integer"}, "b": {"type": "integer", "default": 5}, "c": {"type": "integer"}}
    sig = json_schema_to_signature({"properties": properties, "required": ["a", "c"]})
    assert list(sig.parameters) == ["a", "c", "b"]
    assert sig.bind(1, 2).arguments == {"a": 1, "c": 2}


def test_no_warning_is_emitted_any_more():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        json_schema_to_signature({"properties": {"a": {}}})


@pytest.mark.parametrize("bad", ["a", True, {"a": 1}, None])
def test_malformed_required_raises(bad):
    schema = {"type": "object", "properties": {"a": {}}, "required": bad}
    with pytest.raises(ValueError, match="required"):
        json_schema_to_signature(schema)


def test_properties_branch_required_stay_required_and_keep_positional_order():
    schema = {
        "type": "object",
        "properties": {
            "opt1": {"type": "string"},
            "req1": {"type": "integer"},
            "opt2": {"type": "integer", "default": 7},
            "req2": {"type": "boolean"},
        },
        "required": ["req2", "req1"],
    }
    sig = json_schema_to_signature(schema)
    # required first (in property order), then optional (in property order)
    assert list(sig.parameters) == ["req1", "req2", "opt1", "opt2"]
    assert _defaults(sig) == {
        "req1": Parameter.empty,
        "req2": Parameter.empty,
        "opt1": None,
        "opt2": 7,
    }
    # positional calls bind required params in schema order
    assert sig.bind(1, True).arguments == {"req1": 1, "req2": True}
    with pytest.raises(TypeError):
        sig.bind()


def test_properties_branch_required_wins_over_schema_default():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer", "default": 3}},
        "required": ["a"],
    }
    assert _defaults(json_schema_to_signature(schema)) == {"a": Parameter.empty}


def test_required_matches_raw_property_name_not_pyname():
    schema = {
        "type": "object",
        "properties": {"$first": {"type": "integer"}, "x": {"type": "string"}},
        "required": ["$first"],
    }
    sig = json_schema_to_signature(schema)
    (req,) = [n for n, p in sig.parameters.items() if p.default is Parameter.empty]
    assert req.endswith("first")
    assert _defaults(sig)["x"] is None


def test_default_default_is_a_seam():
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": []}
    sig = json_schema_to_signature(schema, default_default="")
    assert _defaults(sig) == {"a": ""}


def test_parameters_branch_optional_without_default_is_optional():
    """OpenAPI params with no ``required`` (default false) and no schema default."""
    schema = {
        "parameters": [
            {"name": "x_role", "in": "header", "schema": {"type": "string"}},
            {
                "name": "id",
                "in": "path",
                "required": True,
                "schema": {"type": "string"},
            },
            {"name": "n", "in": "query", "schema": {"type": "integer"}},
        ]
    }
    sig = json_schema_to_signature(schema)
    assert list(sig.parameters) == ["id", "x_role", "n"]
    assert _defaults(sig) == {"id": Parameter.empty, "x_role": None, "n": None}


def test_openapi_parameters_names_are_sanitised():
    """Parameter names that are not identifiers are renamed, with a way back (#13)."""
    from ju.json_schema import json_schema_to_signature, schema_param_names

    schema = {
        "title": "op",
        "parameters": [
            {"name": "X-MS-API-ROLE", "in": "header", "schema": {"type": "string"}},
            {"name": "camelCase", "in": "query", "schema": {"type": "integer"}},
            {"name": "class", "in": "query"},
            {"name": "id", "in": "path", "required": True},
        ],
    }
    sig = json_schema_to_signature(schema)
    assert list(sig.names) == ["id", "x_ms_api_role", "camelCase", "class_"]
    assert schema_param_names(schema) == {
        "x_ms_api_role": "X-MS-API-ROLE",
        "camelCase": "camelCase",
        "class_": "class",
        "id": "id",
    }


@pytest.mark.parametrize(
    "default, json_type",
    [
        ([1, 2, 3], "array"),  # ju#10: a Sequence holding no str
        ([], "array"),
        ((1.5, 2.5), "array"),
        (["a", 1], "array"),
        (range(3), "array"),
        ("abc", "string"),  # a str is a Sequence but not an array
        (b"abc", "string"),
        (bytearray(b"abc"), "string"),
        (memoryview(b"abc"), "string"),
        (UserString("abc"), "string"),
        ({"a": 1}, "object"),
        (True, "boolean"),
        (3, "integer"),
        (3.5, "number"),
        (None, "string"),  # no information: falls back to the default
    ],
)
def test_param_default_to_json_type(default, json_type):
    from ju.json_schema import DFLT_PARAM_TO_TYPE

    param = Parameter("p", Parameter.KEYWORD_ONLY, default=default)
    assert DFLT_PARAM_TO_TYPE(param) == json_type


@pytest.mark.parametrize(
    "annotation, default, expected",
    [
        (list, Parameter.empty, {"type": "array"}),
        (list[int], Parameter.empty, {"type": "array", "items": {"type": "integer"}}),
        (
            "tuple[int, ...]",
            Parameter.empty,
            {"type": "array", "items": {"type": "integer"}},
        ),
        (
            list[list[str]],
            Parameter.empty,
            {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        ),
        (
            list[float] | None,
            Parameter.empty,
            {"type": "array", "items": {"type": "number"}},
        ),
        (
            Parameter.empty,
            [1, 2, 3],
            {"type": "array", "items": {"type": "integer"}, "default": [1, 2, 3]},
        ),
        (
            Parameter.empty,
            ["a", "b"],
            {"type": "array", "items": {"type": "string"}, "default": ["a", "b"]},
        ),
        # the annotation wins over the default's elements
        (
            list[float],
            [1, 2],
            {"type": "array", "items": {"type": "number"}, "default": [1, 2]},
        ),
        # no telling: heterogeneous, empty or fixed-length tuples
        (Parameter.empty, [1, "a"], {"type": "array", "default": [1, "a"]}),
        (Parameter.empty, [], {"type": "array", "default": []}),
        (tuple[int, str], Parameter.empty, {"type": "array"}),
        (dict[str, int], Parameter.empty, {"type": "object"}),
        (str, Parameter.empty, {"type": "string"}),
    ],
)
def test_array_params_from_annotation_and_default(annotation, default, expected):
    from ju.json_schema import get_properties

    if annotation == "tuple[int, ...]":
        annotation = tuple[int, ...]
    param = Parameter(
        "p", Parameter.KEYWORD_ONLY, annotation=annotation, default=default
    )
    assert get_properties({"p": param}) == {"p": expected}


def test_annotated_list_params_in_signature_schema():
    from ju.json_schema import signature_to_json_schema

    def f(xs: list[int], names: list = None, ys=(1.5, 2.5)): ...

    props = signature_to_json_schema(f)["properties"]
    assert props["xs"] == {"type": "array", "items": {"type": "integer"}}
    assert props["names"]["type"] == "array" and "items" not in props["names"]
    assert props["ys"]["items"] == {"type": "number"}


@pytest.mark.parametrize("annotation", [bytes, bytearray, memoryview, UserString, str])
def test_bytes_like_and_str_annotations_stay_string(annotation):
    from ju.json_schema import DFLT_PARAM_TO_TYPE

    param = Parameter("p", Parameter.KEYWORD_ONLY, annotation=annotation)
    assert DFLT_PARAM_TO_TYPE(param) == "string"
