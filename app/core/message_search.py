"""Validated exact message filters and deterministic cross-shard pagination."""
from __future__ import annotations

import base64
import binascii
import hashlib
import heapq
import hmac
import json
import re
import secrets
from datetime import datetime, timezone


KINDS = (
    'text', 'image', 'voice', 'card', 'video', 'sticker', 'location', 'app',
    'call', 'system', 'quote', 'link', 'file', 'miniprogram', 'music',
    'video_share', 'chat_history', 'transfer', 'redpacket', 'pat', 'solitaire',
    'kf_template', 'announcement', 'unsupported',
)
FIELDS = ('body', 'filename')
DEFAULT_LIMIT = 20
MAX_LIMIT = 100
MAX_LIMIT_PER_GROUP = 20
_CURSOR_KEY = secrets.token_bytes(32)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_RFC3339 = re.compile(
    r'([0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2})'
    r'(?:\.([0-9]+))?([Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])'
)


def _array(description='', choices=None):
    items = {'type': 'string', 'minLength': 1}
    if choices:
        items['enum'] = list(choices)
    return {'type': 'array', 'minItems': 1, 'items': items, 'description': description}


def _object(properties, required=()):
    schema = {'type': 'object', 'additionalProperties': False, 'properties': properties}
    if required:
        schema['required'] = list(required)
    return schema


SEARCH_TOOL = {
    'type': 'function',
    'function': {
        'name': 'search_wechat_messages',
        'description': 'Exact search across the full history of user-selected chats. '
                       'Filters are ANDed. For requests such as the latest transfer, image, '
                       'video, or sticker, use group_by=kind with every requested kind and '
                       'limit_per_group=1. No relevance ranking or attachment reads.',
        'parameters': _object({
            'chat_ids': _array('Chat IDs from this turn; omission searches all selected chats.'),
            'sender_ids': _array('Stable sender_wxid values, or self for the account owner.'),
            'time': _object({
                'from': {'type': 'string', 'format': 'date-time',
                         'description': 'Inclusive RFC3339 timestamp with offset.'},
                'to': {'type': 'string', 'format': 'date-time',
                       'description': 'Exclusive RFC3339 timestamp with offset.'},
            }),
            'kinds': _array('Exact message kinds, without aliases.', KINDS),
            'text': _object({
                'terms': _array('Literal case-sensitive substrings; no tokenization.'),
                'match': {'enum': ['all', 'any'], 'default': 'all'},
                'fields': {**_array('Fields searched independently.', FIELDS),
                           'default': ['body']},
            }, ('terms',)),
            'sort': {'enum': ['newest', 'oldest'], 'default': 'newest'},
            'limit': {'type': 'integer', 'minimum': 1, 'maximum': MAX_LIMIT,
                      'default': DEFAULT_LIMIT,
                      'description': 'Global match limit when group_by is omitted.'},
            'group_by': {'enum': ['kind'],
                         'description': 'Select independent per-kind limits for the requested kinds.'},
            'limit_per_group': {'type': 'integer', 'minimum': 1,
                                'maximum': MAX_LIMIT_PER_GROUP, 'default': 1,
                                'description': 'Matches per requested kind; only used with group_by=kind.'},
            'cursor': {'type': 'string',
                       'description': 'Unchanged next_cursor from a global search; unsupported with group_by=kind.'},
        }),
    },
}


class SearchError(ValueError):
    """Invalid exact search arguments (safe to report to the caller)."""


def _check_object(value, keys, label):
    if not isinstance(value, dict):
        raise SearchError(f'{label} must be an object')
    if value.keys() - keys:
        raise SearchError(f'{label} contains unknown keys')
    return value


def _strings(value, label, choices=None):
    if (not isinstance(value, list) or not value or any(
            not isinstance(item, str) or not item.strip()
            or (choices is not None and item not in choices) for item in value)):
        raise SearchError(f'{label} must be a non-empty array of valid strings')
    return list(dict.fromkeys(value))


def _timestamp(value, label):
    match = _RFC3339.fullmatch(value) if isinstance(value, str) else None
    if not match:
        raise SearchError(f'{label} must be an RFC3339 timestamp with offset')
    whole, fraction, tz = match.groups()
    try:
        delta = datetime.fromisoformat(whole + ('+00:00' if tz in 'Zz' else tz)) - _EPOCH
    except ValueError as exc:
        raise SearchError(f'{label} is not a valid timestamp') from exc
    # Keep arbitrary fractional precision instead of rounding at microseconds.
    return delta.days * 86400 + delta.seconds, (fraction or '').rstrip('0')


def _validate(store, selected_chat_ids, args):
    args = _check_object(args, {'chat_ids', 'sender_ids', 'time', 'kinds', 'text',
                                'sort', 'limit', 'group_by', 'limit_per_group',
                                'cursor'}, 'arguments')
    selected = _strings(selected_chat_ids, 'selected chats')
    chat_ids = _strings(args.get('chat_ids', selected), 'chat_ids', selected)
    senders = _strings(args['sender_ids'], 'sender_ids') if 'sender_ids' in args else []
    if 'self' in senders:
        if not getattr(store, 'my_wxid', ''):
            raise SearchError('self cannot be resolved for this account')
        senders = list(dict.fromkeys(store.my_wxid if s == 'self' else s for s in senders))
    kinds = _strings(args['kinds'], 'kinds', KINDS) if 'kinds' in args else []
    group_by = args.get('group_by')
    if 'group_by' in args and group_by != 'kind':
        raise SearchError('group_by must be kind')
    if group_by == 'kind' and 'cursor' in args:
        raise SearchError('cursor is not supported with group_by=kind')
    if group_by == 'kind' and 'kinds' not in args:
        raise SearchError('group_by=kind requires kinds')
    times = _check_object(args.get('time', {}), {'from', 'to'}, 'time')
    start, end = (_timestamp(times[k], f'time.{k}') if k in times else None
                  for k in ('from', 'to'))
    if start is not None and end is not None and start >= end:
        raise SearchError('time.from must be earlier than time.to')
    terms, fields, match = [], ['body'], 'all'
    if 'text' in args:
        text = _check_object(args['text'], {'terms', 'fields', 'match'}, 'text')
        terms = _strings(text.get('terms'), 'text.terms')
        fields = _strings(text.get('fields', fields), 'text.fields', FIELDS)
        match = text.get('match', match)
        if match not in ('all', 'any'):
            raise SearchError('text.match must be all or any')
    sort = args.get('sort', 'newest')
    if sort not in ('newest', 'oldest'):
        raise SearchError('sort must be newest or oldest')
    limit = args.get('limit', DEFAULT_LIMIT)
    if type(limit) is not int or not 1 <= limit <= MAX_LIMIT:
        raise SearchError(f'limit must be an integer from 1 to {MAX_LIMIT}')
    limit_per_group = args.get('limit_per_group', 1)
    if type(limit_per_group) is not int or not 1 <= limit_per_group <= MAX_LIMIT_PER_GROUP:
        raise SearchError(
            f'limit_per_group must be an integer from 1 to {MAX_LIMIT_PER_GROUP}')
    scope = {'chat_ids': chat_ids, 'sender_ids': senders, 'kinds': kinds,
             'time': times.copy(), 'sort': sort}
    if group_by:
        scope['group_by'] = group_by
        scope['limit_per_group'] = limit_per_group
    if terms:
        scope['text'] = {'terms': terms, 'fields': fields, 'match': match}
    return scope, start, end, limit, group_by, limit_per_group


def _json(value):
    return json.dumps(value, ensure_ascii=True, separators=(',', ':')).encode('ascii')


def _cursor_token(binding, key):
    payload = _json(key)
    tag = hmac.digest(_CURSOR_KEY, binding + payload, 'sha256')
    return base64.urlsafe_b64encode(tag + payload).decode('ascii').rstrip('=')


def _cursor_key(token, binding):
    try:
        if not isinstance(token, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,512}', token):
            raise ValueError
        raw = base64.urlsafe_b64decode(token + '=' * (-len(token) % 4))
        tag, payload = raw[:32], raw[32:]
        if (not hmac.compare_digest(tag, hmac.digest(_CURSOR_KEY, binding + payload, 'sha256'))
                or token != base64.urlsafe_b64encode(raw).decode('ascii').rstrip('=')):
            raise ValueError
        # Only keys issued by this process for these filters are accepted.
        return tuple(json.loads(payload))
    except (binascii.Error, ValueError, TypeError, RecursionError):
        raise SearchError('invalid cursor or cursor does not match this search') from None


class _ReverseKey:
    """Reverse tuple ordering so heapq can retain the smallest oldest-sorted keys."""

    __slots__ = ('value',)

    def __init__(self, value):
        self.value = value

    def __lt__(self, other):
        return self.value > other.value


def _grouped_rows(pairs, kinds, limit_per_group, newest):
    """Keep an independent bounded top-N heap for each requested message kind."""
    heaps = {kind: [] for kind in kinds}
    for key, row in pairs:
        heap = heaps.get(row['kind'])
        if heap is None:
            continue
        if newest:
            if len(heap) < limit_per_group:
                heapq.heappush(heap, (key, row))
            elif key > heap[0][0]:
                heapq.heapreplace(heap, (key, row))
        else:
            entry = (_ReverseKey(key), row)
            if len(heap) < limit_per_group:
                heapq.heappush(heap, entry)
            elif key < heap[0][0].value:
                heapq.heapreplace(heap, entry)
    return {
        kind: [row for _, row in (
            sorted(heaps[kind], key=lambda item: item[0], reverse=True)
            if newest else sorted(heaps[kind], key=lambda item: item[0].value)
        )]
        for kind in kinds
    }


def search_messages(store, selected_chat_ids, args, *, media_refs=None):
    """Return an exact page. Partial means there may be unseen matches on failed shards."""
    scope, start, end, limit, group_by, limit_per_group = _validate(
        store, selected_chat_ids, args)
    text = scope.get('text', {})
    terms, fields = text.get('terms', []), text.get('fields', [])
    chat_ids = scope['chat_ids']
    senders, kinds = set(scope['sender_ids']), set(scope['kinds'])
    newest = scope['sort'] == 'newest'
    account = getattr(store, 'my_wxid', '')
    binding = hashlib.sha256(_json([
        str(getattr(store, 'data_dir', '')), account, sorted(chat_ids),
        sorted(senders), sorted(kinds), start, end, sorted(terms), sorted(fields),
        text.get('match'), scope['sort'],
    ])).digest()
    cursor = (_cursor_key(args['cursor'], binding)
              if group_by is None and 'cursor' in args else None)
    failed = set()
    counts = dict.fromkeys(chat_ids, 0)

    # SQLite stores whole seconds: ceil both inclusive start and exclusive end.
    # E.g. [10.1, 20.1) includes timestamps 11 through 20.
    def ceil_seconds(bound):
        return None if bound is None else bound[0] + bool(bound[1])

    def eligible():
        for row in store.iter_exact_messages(
                chat_ids, failed.add, since_ts=ceil_seconds(start), until_ts=ceil_seconds(end)):
            chat_id = row['chat_id']
            counts[chat_id] += 1
            ts = (row['ts'], '')
            if ((start is not None and ts < start) or (end is not None and ts >= end)
                    or (senders and row['sender_wxid'] not in senders)
                    or (kinds and row['kind'] not in kinds)):
                continue
            term_fields = {term: [field for field in fields if any(
                term in value for value in row[field])] for term in terms}
            matched = [{'term': term, 'fields': hits} for term, hits in term_fields.items() if hits]
            if terms and (not matched or (text['match'] == 'all' and len(matched) != len(terms))):
                continue
            message_id = 'm_' + hashlib.sha256(_json([
                account, chat_id, row['shard'], row['local_id'],
            ])).hexdigest()
            key = (row['ts'], row['sort_seq'], message_id)
            if cursor is not None and (key >= cursor if newest else key <= cursor):
                continue
            match = {k: v for k, v in row.items() if k not in ('shard', 'sort_seq')}
            match.update(message_id=message_id, matched=matched)
            if media_refs is not None and row['kind'] in ('image', 'video', 'sticker', 'voice'):
                match['_media_ref'] = (row['shard'], row['sort_seq'])
            yield key, match

    def public_matches(rows):
        for row in rows:
            ref = row.pop('_media_ref', None)
            if ref is not None:
                media_refs[row['message_id']] = ref
        return rows

    if group_by == 'kind':
        grouped = _grouped_rows(eligible(), scope['kinds'], limit_per_group, newest)
        return {
            'status': 'partial' if failed else 'complete',
            'scope': scope,
            'limit': limit,
            'limit_per_group': limit_per_group,
            'matches': public_matches([row for kind in scope['kinds'] for row in grouped[kind]]),
            'groups': {
                kind: {'matches': rows, 'next_cursor': None}
                for kind, rows in grouped.items()
            },
            'next_cursor': None,
            'failed_shards': sorted(failed),
            'messages_loaded': counts,
        }

    pick = heapq.nlargest if newest else heapq.nsmallest
    page = pick(limit + 1, eligible(), key=lambda pair: pair[0])
    return {
        'status': 'partial' if failed else 'complete',
        'scope': scope,
        'limit': limit,
        'matches': public_matches([row for _, row in page[:limit]]),
        'next_cursor': _cursor_token(binding, page[limit - 1][0]) if len(page) > limit else None,
        'failed_shards': sorted(failed),
        'messages_loaded': counts,
    }
