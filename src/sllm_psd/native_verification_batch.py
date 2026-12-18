"""Merge ready native target calls; keep original acceptance and feature updates.

Dense groups require equal query width. Left-padded prefix KV is masked, with
original rotary positions. Packing and copy-out are real, charged work. This is
an eager single-device adapter, not paged attention or speculative future KV.
"""
import copy
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace


@dataclass
class VerificationInput:
    input_ids: object
    position_ids: object
    cache: object
    output_hidden_states: bool = True

    @property
    def width(self):
        return int(self.input_ids.shape[1])


def merged_target_forward(torch, target, requests, *, allowed_widths=(8,16)):
    if not requests:
        raise ValueError('Empty verification group')
    widths = {r.width for r in requests}
    if not set(allowed_widths) <= set(range(1,9))|{16} or len(widths) != 1 or not widths <= set(allowed_widths):
        raise ValueError('Group compatible native query widths; no paid q16 padding hidden as q8')
    if len({id(r.cache) for r in requests}) != len(requests):
        raise ValueError('Requests must own distinct caches')
    q = next(iter(widths))
    lengths = [int(r.cache.get_seq_length()) for r in requests]
    maximum = max(lengths)
    layers = len(requests[0].cache.layers)
    if not layers or min(lengths) <= 0:
        raise ValueError('Need initialized full-attention prefix caches')
    for r, n in zip(requests, lengths):
        if r.input_ids.shape[0] != 1 or r.position_ids.shape != r.input_ids.shape or not r.output_hidden_states:
            raise ValueError('Only single-request full-hidden native inputs supported')
        if not torch.equal(r.position_ids, torch.arange(n, n+q, device=r.position_ids.device)[None]):
            raise ValueError('Native positions must follow authoritative cache')
        if len(r.cache.layers) != layers or any(getattr(l, 'is_sliding', False) for l in r.cache.layers):
            raise ValueError('Need matching full-attention dynamic cache layers')
        if any(l.keys.shape[0] != 1 or l.keys.shape[-2] != n or l.values.shape[-2] != n for l in r.cache.layers):
            raise ValueError('Cache layer shape differs from committed prefix')
    combined = copy.deepcopy(requests[0].cache)
    for layer in range(layers):
        for name in ('keys', 'values'):
            tensors = [getattr(r.cache.layers[layer], name) for r in requests]
            padded = [torch.nn.functional.pad(t, (0, 0, maximum-n, 0)) for t, n in zip(tensors, lengths)]
            setattr(combined.layers[layer], name, torch.cat(padded, dim=0))
    ids = torch.cat([r.input_ids for r in requests], dim=0)
    positions = torch.cat([r.position_ids for r in requests], dim=0)
    mask = torch.zeros((len(requests), maximum+q), dtype=torch.long, device=ids.device)
    for i, n in enumerate(lengths):
        mask[i, maximum-n:] = 1
    result = target(input_ids=ids, position_ids=positions, attention_mask=mask,
                    past_key_values=combined, use_cache=True, output_hidden_states=True)
    if result.past_key_values is not combined or int(combined.get_seq_length()) != maximum+q:
        raise ValueError('Target did not extend the provided combined cache')
    if result.logits.shape[:2] != (len(requests), q) or not result.hidden_states:
        raise ValueError('Combined target output shape mismatch')
    # Prepare ALL copies before mutating any authoritative cache. Copy rows to
    # avoid retaining a whole batch allocation through a single long-lived row.
    updates, outputs = [], []
    for i, (r, n) in enumerate(zip(requests, lengths)):
        row = [(l.keys[i:i+1, :, maximum-n:maximum+q].clone(),
                l.values[i:i+1, :, maximum-n:maximum+q].clone()) for l in combined.layers]
        updates.append(row)
        outputs.append(SimpleNamespace(logits=result.logits[i:i+1].clone(), past_key_values=r.cache,
            hidden_states=tuple(h[i:i+1].clone() for h in result.hidden_states), attentions=None))
    for r, row in zip(requests, updates):
        for layer, (keys, values) in zip(r.cache.layers, row):
            layer.keys, layer.values = keys, values
    return outputs, dict(batch=len(requests), query_width=q, context_lengths=lengths,
        padded_context=maximum, left_padding_tokens=sum(maximum-n for n in lengths),
        copied_cache_rows=True, output_row_copies=True, target_calls=1)


def audit_greedy_commit(torch,session,output,before,visible_before):
    """Diagnostic only: every emitted token must be from the paid target logits.

    Cross-shape B1 bitwise parity is a separate test, not implied by this check.
    """
    if visible_before!=before+1:
        raise ValueError('Expected known leading token at verification boundary')
    n=session._known_end-visible_before
    if n<0 or n>output.logits.shape[1]:
        raise ValueError('Committed span exceeds actual target query')
    actual=session.state['output_ids'][:,visible_before:session._known_end]
    expected=output.logits[:,:n].argmax(-1)
    if not torch.equal(actual,expected):
        raise ValueError('Native commit includes a token not selected by actual greedy target logits')
    return dict(passed=True,committed_ids=actual[0].tolist(),target_ids=expected[0].tolist(),
                target_query_width=int(output.logits.shape[1]))


@contextmanager
def precomputed_target(torch, target, expected, output):
    """Serial resume only: return the paid batched result exactly once."""
    original = target.forward
    calls = []
    def forward(*args, **kwargs):
        if calls:
            raise ValueError('Native block called target more than once')
        ids = args[0] if args else kwargs.pop('input_ids', None)
        if len(args) > 1 or ids is None or not torch.equal(ids, expected.input_ids):
            raise ValueError('Native verification candidate changed after grouping')
        if set(kwargs) != {'position_ids', 'past_key_values', 'use_cache', 'output_hidden_states'}:
            raise ValueError('Unexpected native target options')
        if kwargs['past_key_values'] is not expected.cache or not kwargs['use_cache'] or not kwargs['output_hidden_states']:
            raise ValueError('Native target cache/options differ')
        if not torch.equal(kwargs['position_ids'], expected.position_ids) or output.past_key_values is not expected.cache:
            raise ValueError('Native target positions/output cache differ')
        calls.append(True)
        return output
    target.forward = forward
    try:
        yield
        if len(calls) != 1:
            raise ValueError('Native verification did not consume the batched result')
    finally:
        target.forward = original
