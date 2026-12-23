"""The JSON type of parameters that have both an annotation and a default value."""

from collections.abc import Mapping, Sequence
from typing import Any, Dict, Literal, Optional, TypedDict, Union

import pytest

from ju import function_to_json_schema
from ju.rjsf import func_to_form_spec


class Point(TypedDict):
    x: int


def _type(annotation, default):
    def func(x=default): ...

    func.__annotations__ = {"x": annotation}
    return function_to_json_schema(func)["properties"]["x"]["type"]


@pytest.mark.parametrize(
    "annotation, default, expected",
    [
        (float, 1, "number"),
        (Optional[float], 0, "number"),
        (float | None, 1, "number"),
        (str, 1, "string"),
        (bool, 0, "boolean"),
        (int, 2.0, "integer"),
        (int, None, "integer"),
        (Mapping, (), "object"),
        # the default is a word that stands for no value
        (int, "all", "string"),
        (float, "auto", "string"),
        # the default is of a narrower type than the annotation
        (Sequence, "ab", "string"),
        (int, True, "boolean"),
        # the annotation doesn't tell the type
        (Any, 1, "integer"),
        (Any, 1.5, "number"),
        (Union[int, str], "a", "string"),
        (Literal[1, 2], 1, "integer"),
        (object, [1], "array"),
        (tuple[int, ...], (1, 2), "array"),
        (list[Any], [1], "array"),
        (list[Literal["x"]], ["x"], "array"),
        (list[dict[str, int]], [{"a": 1}], "array"),
        (Dict[str, Any], {"a": 1}, "object"),
        (Point, {"x": 1}, "object"),
    ],
)
def test_type_of_an_annotated_parameter_with_a_default(annotation, default, expected):
    assert _type(annotation, default) == expected


def test_a_form_for_a_float_with_a_whole_default_takes_fractions():
    def scale(factor: "float" = 1): ...

    schema = func_to_form_spec(scale, nest_under_field=None)["schema"]
    assert schema["properties"]["factor"] == {"type": "number", "default": 1}
