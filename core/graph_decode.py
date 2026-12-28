"""Décodage par graphe CUDA (Khemkapital Agent) avec cache KV statique et réutilisation de préfixe.

Chemin:
    RoleEngine.generate() / TextHarness.generate() -> ResidentDecode / SafeResidentDecode
        -> prepare(key, tokens, needed) -> prefill() (segmenté, eager) -> capture() -> replay() (1 lancement/token)
        -> finish() -> reçu (captures, replayed_tokens, kv_growths, eager_fallback) -> Feedback

Contrats:
    - Un flux CUDA privé par graphe live: détruire un graphe n'invalide jamais le workspace cuBLAS d'un autre.
    - Capture en mode ``thread_local``; ``torch.cuda.empty_cache()`` est suspendu pendant la capture.
    - En cas d'échec CUDA/capture, bascule propre en eager avec ``failed`` / ``failed_detail`` dans le reçu.
    - ``_roll_update`` maintient le tampon circulaire pour les couches à fenêtre glissante.

Math:
    - Croissance alignée sur le pas: capacity = ceil(needed / granule) * granule.
    - Libération du cache allocateur PyTorch uniquement si (reserved - allocated) > max(64 MiB, 0.08 * total_vram) ou free_vram < 0.25 * total_vram.
"""
from __future__ import annotations

import threading

VERSION = 'graph_decode_v1'

_CAPTURE_LOCK = threading.RLock()


def _guard_empty_cache():
    """Make ``torch.cuda.empty_cache`` wait for a capture in progress (installed once, at the first decoder)."""
    import torch
    current = torch.cuda.empty_cache
    if getattr(current, '_khemkapital_agent_capture_guard', False):
        return

    def empty_cache(*args, _release=current, **kwargs):
        with _CAPTURE_LOCK:
            return _release(*args, **kwargs)

    empty_cache._khemkapital_agent_capture_guard = True
    empty_cache.__doc__ = current.__doc__
    import torch.cuda.memory as memory
    if getattr(memory, 'empty_cache', None) is current:
        memory.empty_cache = empty_cache
    torch.cuda.empty_cache = empty_cache


def precompute_nested_absmax(model) -> int:
    """Store the dequantized double-quant scales once, as bitsandbytes recomputes them on every call.

    bitsandbytes rebuilds ``absmax = dequantize_blockwise(absmax, state2) + offset`` (float32) inside every
    4-bit matmul. The values depend only on the weights, so computing them once is exact; it removes one
    dequantization kernel per linear layer per token.
    """
    import torch
    import bitsandbytes.functional as F
    count = 0
    for module in model.modules():
        weight = getattr(module, 'weight', None)
        state = getattr(weight, 'quant_state', None)
        if state is None:
            continue
        # A reload from the serialized NF4 cache can leave the small lookup tables on the CPU; they were
        # then copied to the GPU on every call (and a graph capture refuses that copy). Same values.
        for name in ('code', 'absmax'):
            value = getattr(state, name, None)
            if isinstance(value, torch.Tensor) and value.device != weight.device:
                setattr(state, name, value.to(weight.device))
        nested = getattr(state, 'state2', None)
        if nested is not None:
            for name in ('code', 'absmax'):
                value = getattr(nested, name, None)
                if isinstance(value, torch.Tensor) and value.device != weight.device:
                    setattr(nested, name, value.to(weight.device))
        if not getattr(state, 'nested', False):
            continue
        absmax = F.dequantize_blockwise(state.absmax, state.state2)
        absmax += state.offset
        state.absmax = absmax if absmax.dtype == torch.float32 else absmax.float()
        state.nested, state.state2, state.offset = False, None, None
        count += 1
    return count


_CAPTURE_STREAM = None


def _capture_stream():
    """Side stream whose cuBLAS workspace the host creates at startup; the first decoder to capture adopts it."""
    global _CAPTURE_STREAM
    import torch
    if _CAPTURE_STREAM is None:
        _CAPTURE_STREAM = torch.cuda.Stream()
    return _CAPTURE_STREAM


# cudaStream_t of each live captured graph -> the ResidentDecode owning it (guarded by _CAPTURE_LOCK).
_GRAPH_STREAMS = {}


def _private_capture_stream(owner):
    """A capture stream on which no other live graph was captured.

    cuBLAS keeps one workspace per (handle, stream) and a captured graph embeds that workspace's address. In torch
    2.12, ``CUDAGraph.reset()`` frees the workspace of the graph's capture stream: a second graph captured on the same
    stream would keep replaying into freed memory (illegal address once ``empty_cache`` returns the segment; bench of
    2026-11-09: one stream per graph replays exactly after the other graph's reset). ``torch.cuda.Stream()`` hands out
    a round-robin pool of 32 streams; a stream still holding another live graph is skipped."""
    import torch
    with _CAPTURE_LOCK:
        taken = {handle for handle, holder in _GRAPH_STREAMS.items() if holder is not owner}
        stream = owner._stream or _capture_stream()
        while stream.cuda_stream in taken:
            stream = torch.cuda.Stream()
        return stream


def _prefill_views(cache) -> None:
    """Prefill attends over the filled positions only (HF "Cache strategies", fixed-size cache).

    A static layer returns its whole ``max_cache_len`` storage, so a prefill chunk would attend over every masked
    position. For a multi-token update, the layer returns the view ``[0:end]`` (a view, not a copy) and reports that
    length to the mask; a single-token step keeps the full static shapes the captured graph replays.
    """
    for layer in getattr(cache, 'layers', ()) or ():
        if getattr(layer, '_khemkapital_agent_prefill_views', False) or not hasattr(layer, 'cumulative_length'):
            continue
        update, mask_sizes = layer.update, layer.get_mask_sizes

        def view_update(key_states, value_states, *args, _layer=layer, _update=update, **kwargs):
            keys, values = _update(key_states, value_states, *args, **kwargs)
            if key_states.shape[-2] > 1:
                end = int(_layer.cumulative_length)
                return keys[..., :end, :], values[..., :end, :]
            return keys, values

        def view_mask_sizes(query_length, *args, _layer=layer, _sizes=mask_sizes, **kwargs):
            if query_length > 1 and getattr(_layer, 'is_initialized', False):
                return int(_layer.cumulative_length) + int(query_length), 0
            if query_length > 1:
                return int(query_length), 0
            return _sizes(query_length, *args, **kwargs)

        layer.update, layer.get_mask_sizes = view_update, view_mask_sizes
        layer._khemkapital_agent_prefill_views = True


class ResidentDecode:
    """Persistent static KV cache and captured decode graph of one resident text model.

    Contract (Hugging Face "Cache strategies": fixed-size cache, prefix caching, iterative generation, crop)
    - The cache belongs to the resident model and survives its requests. A request with the same binding reuses the
      longest common token prefix in place: the cache length is rolled back to it (no copy, no clone), and
      ``generate`` prefills only the remaining tokens.
    - Capacity follows the requests: when a request needs more positions than the cache holds, a larger cache is
      allocated once, the common prefix is copied into it, and the graph is captured again. No size is declared.
    - The decode graph is captured once per cache and replayed by every later request; only the attention mask and
      positions are reset per request.
    - ``finish(tokens)`` records the tokens whose keys/values are in the cache, whatever the request's outcome: a
      rejected or cancelled answer still leaves its prompt reusable.
    - ``forget()`` drops the graph and the cache; the host calls it before the model's memory is released.
    """
    GRANULE = 1024  # capacity grows by whole kilotoken steps, so a growing conversation recaptures rarely

    def __init__(self, base, *, granule: int | None = None):
        import torch
        _guard_empty_cache()
        self.base = base
        self.dtype = base.dtype
        self._torch = torch
        self.granule = int(granule) if (granule is not None and int(granule) >= 64) else int(self.GRANULE)
        self.cache = None
        self.capacity = 0
        self.tokens: tuple = ()
        self.key = None
        self.graph = None
        self.failed = None
        self.failed_detail = None
        self.original = None
        self.inp = self.pos = self.pid = self.mask = self.logits = None
        self.captures = 0
        self.replays = 0
        self._request_replays = 0
        self._fresh = False
        self._reused = 0
        self._grown = False
        self._segmented = None
        self._stream = None

    @property
    def max_cache_len(self):
        return self.capacity

    def nbytes(self) -> int:
        total = 0
        for layer in getattr(self.cache, 'layers', ()) or ():
            for value in (getattr(layer, 'keys', None), getattr(layer, 'values', None)):
                if value is not None and hasattr(value, 'untyped_storage'):
                    total += value.untyped_storage().nbytes()
        return total

    def _layers(self):
        return getattr(self.cache, 'layers', ()) or ()

    def _set_length(self, value: int):
        # The cache tensors were created under inference mode (generate): they are updated under it too.
        with self._torch.inference_mode():
            for layer in self._layers():
                counter = getattr(layer, 'cumulative_length', None)
                if counter is not None and hasattr(counter, 'fill_'):
                    counter.fill_(value)

    def length(self) -> int:
        return int(self.cache.get_seq_length()) if self.cache is not None else 0

    def prepare(self, key, tokens, needed: int) -> dict:
        """Make the cache ready for one request; return the reuse receipt."""
        from transformers import StaticCache
        tokens = list(tokens)
        common = 0
        if key is not None and key == self.key and self.cache is not None:
            for old, new in zip(self.tokens, tokens[:-1]):
                if old != new:
                    break
                common += 1
        self._grown = needed > self.capacity
        if self._grown:
            step_g = max(64, int(getattr(self, 'granule', self.GRANULE)))
            capacity = -(-int(needed) // step_g) * step_g
            grown = StaticCache(config=self.base.config, max_cache_len=capacity)
            _prefill_views(grown)
            if common:
                with self._torch.inference_mode():
                    for index, layer in enumerate(self._layers()):
                        grown.update(layer.keys[..., :common, :], layer.values[..., :common, :], index)
            self._drop_graph()
            self.cache, self.capacity = grown, capacity
            self.failed = None
            if self.cache is not None and not common:
                self._set_length(0)
        else:
            self._set_length(common)
        self.key = key
        self.tokens = tuple(tokens[:common])
        self._reused = common
        self._fresh = True
        self._request_replays = 0
        self._segmented = None
        return {'schema': 'khemkapital_agent_resident_kv_v1', 'reused_tokens': common, 'capacity_tokens': self.capacity,
                'grown': self._grown, 'resident_bytes': self.nbytes(), 'logical_bytes': self.nbytes(),
                'binding_sha256': key, 'full_input_preserved': True,
                **({} if common or key is None else {'reason': 'no_common_prefix'}),
                **({} if key is not None else {'reason': 'no_conversation_scope'})}

    def prefill(self, input_ids, segment, cancel_event=None, step=None) -> int:
        """Prefill the tokens after the cache's current length in segments of ``segment`` tokens (HF chunked prefill).

        Contract: every input token is processed, in order, into this resident cache; the segments stop when at most
        one segment remains, which ``generate`` prefills itself (its logits start the answer). ``step`` runs before
        every segment: the native turn's forward boundary, where another resident model may take its step. From an
        empty cache
        the split is the one Transformers' chunked prefill makes ([0:s], [s:2s], ...); after a reused prefix it
        starts at the prefix, so a long new block is never one dense attention forward.
        Returns the number of tokens prefilled here."""
        torch = self._torch
        if self.cache is None or not segment:
            return 0
        segment = int(segment)
        total = int(input_ids.shape[-1])
        start = position = self.length()
        import logging, time
        log = logging.getLogger("khemkapital_agent.llm_host")
        timings = []
        while total - position > segment:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError('Context preparation canceled')
            if step is not None:
                step()
            began = time.perf_counter()
            end = position + segment
            cache_position = torch.arange(position, end, device=input_ids.device)
            self.original(input_ids=input_ids[:, position:end], past_key_values=self.cache,
                          cache_position=cache_position, position_ids=cache_position.view(1, -1),
                          attention_mask=torch.ones((1, end), device=input_ids.device, dtype=torch.long),
                          use_cache=True, logits_to_keep=1)
            position = end
            # Only return cached blocks to the driver when allocator fragmentation is genuinely elevated
            # (or free VRAM falls under 25% of total), avoiding unnecessary stalls on large GPUs.
            if torch.cuda.is_available():
                reserved = torch.cuda.memory_reserved()
                allocated = torch.cuda.memory_allocated()
                free_v, total_v = torch.cuda.mem_get_info()
                if (reserved - allocated) > max(64 * 1024 * 1024, int(total_v * 0.08)) or free_v < int(total_v * 0.25):
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            timings.append(round((time.perf_counter() - began) * 1000))
        if self.length() != position:
            raise RuntimeError('Resident cache length differs from the prefilled tokens')
        if timings:
            log.info('segmented_prefill from=%d to=%d of=%d segment=%d segments=%d ms=%d', start, position, total, segment,
                     len(timings), sum(timings))
        self._segmented = {'segment_tokens': segment, 'prefilled_tokens': position - start,
                           'segments': (position - start) // segment, 'segment_ms': timings}
        return position - start

    def finish(self, tokens) -> int:
        """Record the tokens whose keys/values the cache now holds (prompt at least, generated tokens when known)."""
        if self.cache is None:
            return 0
        tokens = list(tokens)
        length = min(self.length(), len(tokens))
        self._set_length(length)
        self.tokens = tuple(tokens[:length])
        return length

    def _drop_graph(self):
        # A captured graph keeps a private memory pool until it is reset (PyTorch CUDA Graphs): reset it explicitly.
        # reset() also frees the cuBLAS workspace of this decoder's capture stream, which no other live graph uses.
        graph, self.graph = self.graph, None
        self.inp = self.pos = self.pid = self.mask = self.logits = None
        if graph is not None:
            handle = self._stream.cuda_stream if self._stream is not None else None
            with _CAPTURE_LOCK:
                try:
                    graph.reset()
                except Exception:
                    pass
                if _GRAPH_STREAMS.get(handle) is self:
                    del _GRAPH_STREAMS[handle]

    def forget(self):
        self._drop_graph()
        self.cache = None
        self.capacity = 0
        self.tokens = ()
        self.key = None

    @property
    def receipt(self):
        return {'version': VERSION + '+resident', 'max_cache_len': self.capacity, 'captured': self.graph is not None,
                'captures': self.captures, 'replayed_tokens': self._request_replays, 'eager_fallback': self.failed,
                'prefix_loaded_tokens': self._reused, 'cache_grown': self._grown,
                'segmented_prefill': self._segmented}

    def __enter__(self):
        # Contract (Accelerate hooks): an instance-level forward may already exist; it is saved and restored as is.
        self._had_instance_forward = 'forward' in self.base.__dict__
        self._instance_forward = self.base.__dict__.get('forward')
        self.original = self.base.forward
        self.base.forward = self._forward
        return self

    def __exit__(self, *_):
        if self._had_instance_forward:
            self.base.forward = self._instance_forward
        else:
            self.base.__dict__.pop('forward', None)
        return False

    def _capture(self, input_ids, position: int):
        torch = self._torch
        self.inp = input_ids.detach().clone()
        self.pos = torch.tensor([position], device=input_ids.device)
        self.pid = self.pos.view(1, 1).clone()
        self.mask = torch.full((1, 1, 1, self.capacity), torch.finfo(self.dtype).min,
                               device=input_ids.device, dtype=self.dtype)
        self.mask[..., :position + 1] = 0
        kwargs = dict(past_key_values=self.cache, cache_position=self.pos, position_ids=self.pid,
                      attention_mask=self.mask, use_cache=True, logits_to_keep=1)
        stream = self._stream = _private_capture_stream(self)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):  # warm-up writes this token's own key/value at `position`
                self.original(self.inp, **kwargs)
        torch.cuda.current_stream().wait_stream(stream)
        self._set_length(position)
        graph = torch.cuda.CUDAGraph()
        # Other model owners' threads may allocate meanwhile (thread_local mode keeps their calls legal); the lock
        # holds back their empty_cache, which the allocator refuses while a capture is underway.
        with _CAPTURE_LOCK, torch.cuda.graph(graph, stream=stream, capture_error_mode='thread_local'):
            self.logits = self.original(self.inp, **kwargs).logits
        with _CAPTURE_LOCK:
            _GRAPH_STREAMS[stream.cuda_stream] = self
        self.graph = graph
        self.captures += 1
        self._fresh = False

    def _forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                 cache_position=None, logits_to_keep=0, **kwargs):
        single = (input_ids is not None and input_ids.dim() == 2 and tuple(input_ids.shape) == (1, 1)
                  and kwargs.get('inputs_embeds') is None
                  and past_key_values is self.cache and self.failed is None)
        if not single:
            return self.original(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                 past_key_values=past_key_values, cache_position=cache_position,
                                 logits_to_keep=logits_to_keep, **kwargs)
        position = int(cache_position[-1]) if cache_position is not None else int(self.cache.get_seq_length())
        if self.graph is None:
            try:
                self._capture(input_ids, position)
            except Exception as error:  # capture unsupported here: this cache continues eagerly
                torch = self._torch
                try:
                    torch.cuda.synchronize()  # surface a deferred CUDA error before continuing
                except Exception as deferred:
                    error = deferred
                self.failed_detail = type(error).__name__ + ': ' + str(error)
                self.failed = self.failed_detail[:200]
                self.graph = None
                self._set_length(position)
                return self.original(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                     past_key_values=past_key_values, cache_position=cache_position,
                                     logits_to_keep=logits_to_keep, **kwargs)
        if self._fresh:
            # A new request on a kept graph: only positions up to the current one are visible.
            self.mask.fill_(self._torch.finfo(self.dtype).min)
            self.mask[..., :position + 1] = 0
            self._fresh = False
        self.inp.copy_(input_ids)
        self.pos.fill_(position)
        self.pid.fill_(position)
        self.mask[..., position] = 0
        self.graph.replay()
        self.replays += 1
        self._request_replays += 1
        from transformers.modeling_outputs import CausalLMOutputWithPast
        return CausalLMOutputWithPast(logits=self.logits.clone(), past_key_values=self.cache)


def _roll_update(layer, index):
    """The native full-window, single-token update of a StaticSlidingWindowLayer (Transformers 5.14), with its
    ``[-1]`` index tensor allocated once: creating it at every token copies from the host, which a graph cannot
    capture. Same operations, same values; every other update goes to the native method."""
    native = layer.update

    def update(key_states, value_states, *args, **kwargs):
        if not (layer.is_initialized and key_states.shape[-2] == 1
                and layer.cumulative_length_int >= layer.max_cache_len):
            return native(key_states, value_states, *args, **kwargs)
        layer.cumulative_length_int += 1
        new_keys = layer.keys.roll(-1, dims=-2)
        new_values = layer.values.roll(-1, dims=-2)
        new_keys[:, :, index] = key_states
        new_values[:, :, index] = value_states
        layer.keys.copy_(new_keys)
        layer.values.copy_(new_values)
        return layer.keys, layer.values
    return update

