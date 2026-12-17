#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Canonicalise NumPy- and Python-version-variant spellings in rendered signatures.

The Python axis is narrower: 3.14 renders ``typing.Union``/``Optional`` as
``X | Y`` / ``X | None``, which is rewritten to the pre-3.14 ``Union[...]`` /
``Optional[...]`` spelling (see ``_legacy_unions``). The rest of this docstring
covers the NumPy axis.

``numpy.typing.NDArray[np.float64]`` is an alias whose repr embeds NumPy's own
shape type-parameter, and NumPy has respelled it four times across 2.x:

    numpy 2.0/2.1  ->  numpy.ndarray[Any, numpy.dtype[numpy.float64]]
    numpy 2.2      ->  numpy.ndarray[tuple[int, ...], numpy.dtype[numpy.float64]]
    numpy >= 2.3   ->  numpy.ndarray[tuple[Any, ...], numpy.dtype[numpy.float64]]
    numpy >= 2.5   ->  NDArray[numpy.float64]

From 2.5 on, NDArray is a PEP 695 ``type`` alias, so it renders by name in every
position (bare, and nested inside ``Optional``/``Tuple``/``Union``) and has no
shape slot at all. A hand-written ``np.ndarray[...]`` still expands the old way.

``inspect.formatannotation`` adds a fourth axis: it strips the ``typing.``
prefix only when the outermost annotation lives in ``typing``, so the very same
alias renders ``tuple[typing.Any, ...]`` bare and ``tuple[Any, ...]`` nested
inside ``Union``/``Optional``/``Tuple``.

None of that is a ManipulaPy fact - ManipulaPy always writes ``NDArray[...]``
and never spells a shape parameter itself - so the shape slot is rewritten to
one canonical form before a signature is frozen or compared. Only the shape
slot of a ``numpy.ndarray[SHAPE, numpy.dtype[...]]`` alias is touched, and the
2.5 name form ``NDArray[numpy.<dtype>]`` is expanded into that same canonical
alias: the dtype, the parameter names, their order, their defaults and every
non-NumPy annotation are left byte-for-byte intact.

The rewrite has a cost that the rendered signature alone cannot pay back: an
author who respells an annotation *on purpose* - say ``NDArray[np.float64]``
-> ``np.ndarray[Any, np.dtype[np.float64]]``, which drops the shape typing -
lands in exactly the same canonical string as a NumPy upgrade does. That is
real API drift, and at the rendered-signature layer the two causes are
genuinely indistinguishable. ``annotation_sources`` supplies the missing
facet: what the author literally *wrote*, read back from the AST. It changes
when the annotation is edited and does not change when NumPy changes its repr,
so freezing it alongside the canonical signature restores the lost signal
without reintroducing the cross-version false positives.

Copyright (c) 2025 Mohamed Aboelnasr
Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
"""

import ast
import inspect
import re
import textwrap
from typing import Any, Callable, Dict, List, Tuple

# Every shape spelling NumPy 2.x has shipped, times the typing.-prefix variants
# inspect.formatannotation can produce. Enumerated literally (never a wildcard)
# so the rewrite cannot silently swallow an unrecognised annotation.
_SHAPE_SPELLINGS = (
    "Any",
    "typing.Any",
    "tuple[int, ...]",
    "tuple[Any, ...]",
    "tuple[typing.Any, ...]",
)

# Canonical form is the numpy 2.2 spelling, which is what the checked-in
# goldens already contain - so normalising is a no-op on them and no frozen
# value has to be regenerated. The token asserts nothing about the shape; it is
# purely a canonicalisation placeholder.
_CANONICAL_PREFIX = "numpy.ndarray[tuple[int, ...], "

_SHAPE_RE = re.compile(
    r"numpy\.ndarray\[(?:"
    + "|".join(re.escape(spelling) for spelling in _SHAPE_SPELLINGS)
    + r"), (?=numpy\.dtype\[)"
)


# numpy >= 2.5 renders the alias by name. The dtype must be a plain
# ``numpy.<identifier>`` (never a wildcard), so a generic or unfamiliar dtype
# argument stays visible instead of being absorbed; the lookbehind keeps a
# qualified ``numpy.typing.NDArray`` or a longer name such as ``MyNDArray``
# out of the rewrite.
_BARE_NDARRAY_RE = re.compile(r"(?<![\w.])NDArray\[(numpy\.[A-Za-z_]\w*)\]")


def _expand_bare_ndarray(match: "re.Match[str]") -> str:
    return f"{_CANONICAL_PREFIX}numpy.dtype[{match.group(1)}]]"


# Python 3.14 renders ``typing.Union``/``Optional`` with PEP 604 syntax
# (``X | Y``, ``X | None``); 3.13 and earlier spell the same objects
# ``Union[X, Y]``, ``Optional[X]`` and ``Union[X, Y, NoneType]``. The interpreter
# picks the spelling, so 3.14's is rewritten to the older one, which is what the
# checked-in goldens contain. What the author wrote (``Optional[X]`` or
# ``X | None``) is still frozen by the annotation-source facet.
_UNION_SEPARATOR = " | "
# Separators between the pieces of a rendered signature that can hold an
# annotation: parameters and type arguments, ``name: annotation``,
# ``annotation = default`` and the return arrow.
_PIECE_SEPARATORS = (", ", ": ", " = ", " -> ")
_CLOSERS = {"[": "]", "(": ")", "{": "}"}


def _legacy_union(operands: List[str]) -> str:
    """Spell a union the way ``typing`` renders it on Python 3.13 and earlier."""
    if "None" in operands:
        others = [operand for operand in operands if operand != "None"]
        if len(others) == 1:
            return f"Optional[{others[0]}]"
        operands = [
            "NoneType" if operand == "None" else operand for operand in operands
        ]
    return f"Union[{', '.join(operands)}]"


def _end_of_quoted(text: str, start: int) -> int:
    """Index just past the string literal that opens at ``text[start]``."""
    quote, i = text[start], start + 1
    while i < len(text) and text[i] != quote:
        i += 2 if text[i] == "\\" else 1
    return i + 1


def _legacy_unions(text: str, i: int = 0, closer: str = "") -> Tuple[str, int]:
    """Rewrite the ``X | Y`` unions in ``text[i:]`` up to ``closer``.

    Returns the rewritten text and the index just past ``closer``. Bracketed
    groups recurse, and quoted defaults are copied verbatim, so a ``|`` inside a
    string is never read as a union.
    """
    out: List[str] = []
    operands: List[str] = []
    current: List[str] = []

    def finish_piece() -> None:
        operands.append("".join(current))
        out.append(_legacy_union(operands) if len(operands) > 1 else operands[0])
        operands.clear()
        current.clear()

    while i < len(text) and text[i] != closer:
        char = text[i]
        if char in "'\"":
            end = _end_of_quoted(text, i)
            current.append(text[i:end])
            i = end
        elif char in _CLOSERS:
            inner, i = _legacy_unions(text, i + 1, _CLOSERS[char])
            current.append(char + inner + _CLOSERS[char])
        elif text.startswith(_UNION_SEPARATOR, i):
            operands.append("".join(current))
            current.clear()
            i += len(_UNION_SEPARATOR)
        else:
            separator = next(
                (sep for sep in _PIECE_SEPARATORS if text.startswith(sep, i)), None
            )
            if separator is None:
                current.append(char)
                i += 1
            else:
                finish_piece()
                out.append(separator)
                i += len(separator)
    finish_piece()
    return "".join(out), i + 1


def canonical_signature(text: str) -> str:
    """Return ``text`` with NumPy ndarray shape parameters and Python 3.14's
    union spelling canonicalised."""
    text = _BARE_NDARRAY_RE.sub(_expand_bare_ndarray, text)
    text = _SHAPE_RE.sub(_CANONICAL_PREFIX, text)
    return _legacy_unions(text)[0]


# Recorded instead of an annotation map when the source text cannot be read
# back (C implementations, exec'd or generated code, wrappers that hide their
# definition). Spelled as a one-entry map with an obviously bracketed key so it
# can never be confused with "the function has no annotations" - an empty map -
# nor with a real parameter name.
UNAVAILABLE_ANNOTATION_SOURCES: Dict[str, str] = {
    "<annotation-source>": "<unavailable>"
}


def _annotation_text(node: ast.expr) -> str:
    """Layout-independent source text of one annotation expression.

    ``ast.unparse`` rather than the raw source slice: it preserves exactly the
    names the author wrote - ``NDArray[np.float64]`` stays ``NDArray[...]``,
    ``np.ndarray[Any, np.dtype[np.float64]]`` stays spelled out - while
    discarding line breaks, indentation and padding, so reflowing a long
    annotation is not frozen as API drift.
    """
    return ast.unparse(node)


def annotation_sources(fn: Callable[..., Any]) -> Dict[str, str]:
    """Return ``{parameter: annotation source text}`` as the author wrote it.

    Keyed by parameter name plus ``"return"`` for the return annotation;
    unannotated parameters are omitted (their disappearance is already visible
    in the rendered signature). Returns
    :data:`UNAVAILABLE_ANNOTATION_SOURCES` when the definition's source cannot
    be recovered.
    """
    target = inspect.unwrap(fn)
    target = getattr(target, "__func__", target)
    try:
        source = textwrap.dedent(inspect.getsource(target))
        definition = ast.parse(source).body[0]
    except (OSError, TypeError, SyntaxError, ValueError, IndexError):
        return dict(UNAVAILABLE_ANNOTATION_SOURCES)
    if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return dict(UNAVAILABLE_ANNOTATION_SOURCES)

    args = definition.args
    parameters = [
        *args.posonlyargs,
        *args.args,
        *([args.vararg] if args.vararg else []),
        *args.kwonlyargs,
        *([args.kwarg] if args.kwarg else []),
    ]
    sources = {
        arg.arg: _annotation_text(arg.annotation)
        for arg in parameters
        if arg.annotation is not None
    }
    if definition.returns is not None:
        sources["return"] = _annotation_text(definition.returns)
    return sources
