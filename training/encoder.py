"""Fixed text features, shared with TypeScript. No learned weights or labels."""

import re
from collections.abc import Sequence


ENCODER_VERSION = 1
FEATURE_NAMES = ('spelling', 'length', 'kind', 'case')
# Separate embedding tables will use these sizes in the next ticket.
# Index 0 in every table is reserved for padding.
FEATURE_SIZES = (1025, 33, 5, 6)
TOKEN_PATTERN = re.compile(r'\d+(?:st|nd|rd|th)\b|\d+|[A-Za-z]+|[^\w\s]', re.ASCII)


def tokenize(text: str) -> list[str]:
    if not text.isascii():
        raise ValueError('Encoder v1 supports ASCII English text only.')

    tokens = TOKEN_PATTERN.findall(text)

    if ''.join(tokens) != re.sub(r'\s', '', text, flags=re.ASCII):
        raise ValueError('Text contains unsupported characters, such as underscores.')

    return tokens


def spelling_hash(token: str) -> int:
    """FNV-1a, lowercase ASCII bytes, unsigned 32-bit overflow."""
    value = 2166136261

    for byte in token.lower().encode('ascii'):
        value = ((value ^ byte) * 16777619) & 0xffffffff

    return value


def encode_token(token: str) -> tuple[int, int, int, int]:
    if tokenize(token) != [token]:
        raise ValueError(f'Expected one nonempty token, got {token!r}.')

    if re.fullmatch(r'[A-Za-z]+', token):
        kind = 1
    elif re.fullmatch(r'[0-9]+', token):
        kind = 2
    elif re.fullmatch(r'[0-9]+(?:st|nd|rd|th)', token):
        kind = 3
    else:
        kind = 4

    letters = ''.join(char for char in token if char.isalpha())

    if not letters:
        case = 5
    elif letters.islower():
        case = 1
    elif letters.isupper():
        case = 2
    elif letters[0].isupper() and letters[1:].islower():
        case = 3
    else:
        case = 4

    return (1 + spelling_hash(token) % 1024, min(len(token), 32), kind, case)


def encode_tokens(tokens: Sequence[str]) -> tuple[tuple[int, int, int, int], ...]:
    return tuple(encode_token(token) for token in tokens)


def encode_text(text: str) -> dict:
    tokens = tokenize(text)

    return {'tokens': tokens, 'feature_ids': encode_tokens(tokens)}
