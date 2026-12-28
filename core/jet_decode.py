"""Décodage CUDA pour le cache hybride natif de Jet-Nemotron (LLM_2).

Chemin:
    RoleEngine._create_decoder(model_type='jet_nemotron') -> JetDecode (hérite de ResidentDecode)
        -> prefill() natif -> _stage() vers tampons device fixes -> _capture() -> replay() 1 token
        -> grow() (conservation des états récurrents/conv sans refaire le prefill) -> Feedback

Contrats:
    - Attention complète: indices absolus. Attention glissante (SWA): tampon circulaire (ring buffer).
    - Attention linéaire (GatedDeltaNet): copie directe des états ``(recurrent_state, conv_state)``.
    - ``grow()`` remet l'anneau SWA en ordre chronologique via ``roll(-(pos % W))`` avant recréation des tampons.
    - Après le premier replay, les tenseurs de prefill natifs sont libérés; seul le tampon statique reste résident.

Math:
    - Taille tampon par couche: width = min(sliding_window, capacity) si SWA, sinon capacity.
    - Index d'écriture SWA en replay: idx = pos mod width (softmax mono-requête invariant à une permutation jointe de K, V).
"""
import sys
from contextlib import ExitStack

from core.graph_decode import ResidentDecode


class JetDecode(ResidentDecode):
    """Prefill natively, then replay one token against stable device buffers."""

    def __init__(self, base, *, granule=None):
        super().__init__(base, granule=granule)
        self.cache_type = sys.modules[type(base).__module__].JetNemotronCache
        self.buffers = []

    def forget(self):
        super().forget()
        self.buffers.clear()

    def prepare(self, key, tokens, needed):
        self._grown = needed > self.capacity
        if self._grown:
            self.forget()
            self.capacity = -(-needed // self.granule) * self.granule
        self.key, self.tokens = key, ()
        self.cache = self.cache_type()
        self.cache.layers = []
        self.cache._khemkapital_agent_jet = True
        self.failed = self.failed_detail = self._segmented = None
        self._fresh = True
        self._request_replays = self._reused = 0
        return dict(capacity_tokens=self.capacity, reused_tokens=0, grown=self._grown)

    def grow(self, needed):
        """Carry the recurrent state across a capacity change without refilling the prompt."""
        position = self.length()
        if self._request_replays:
            for state in self.cache.states:
                pair = state["attn_state"]
                if pair and position % pair[0].shape[-2]:
                    # Restore chronological order for native prefill and re-staging.
                    shift = -(position % pair[0].shape[-2])
                    state["attn_state"] = tuple(t.roll(shift, -2) for t in pair)
        self._drop_graph()
        self.buffers.clear()
        self.capacity = -(-needed // self.granule) * self.granule
        self._fresh = self._grown = True
        self._request_replays = 0
        self._reused = position

    def _set_length(self, value):
        if self.cache is not None:
            self.cache._seen_tokens[:] = [value] * len(self.cache.states)

    def nbytes(self):
        return sum(t.numel() * t.element_size() for pair in self.buffers for t in pair)

    def _stage(self, position):
        # Full attention uses absolute indices. SWA uses a ring, since the
        # single-query softmax is invariant to a joint permutation of K and V.
        for i, state in enumerate(self.cache.states):
            kv = state["attn_state"]
            src = kv or (state["recurrent_state"], state["conv_state"])
            if i == len(self.buffers):
                window = getattr(self.base.model.layers[i].self_attn, "sliding_window", None)
                width = min(window or self.capacity, self.capacity)
                self.buffers.append(tuple(
                    t.new_zeros((*t.shape[:-2], width, t.shape[-1]) if kv else t.shape)
                    for t in src
                ))
            for dst, t in zip(self.buffers[i], src):
                if kv:
                    dst.zero_()
                    width = dst.shape[-2]
                    offset = (position - t.shape[-2]) % width
                    first = min(width - offset, t.shape[-2])
                    dst[..., offset:offset+first, :].copy_(t[..., :first, :])
                    if first < t.shape[-2]:
                        dst[..., :t.shape[-2]-first, :].copy_(t[..., first:, :])
                else:
                    dst.copy_(t)

    def _capture(self, input_ids, position):
        self._stage(position)
        static = self.cache_type()
        static.layers = []
        static._seen_tokens = list(self.cache._seen_tokens)
        for state, pair in zip(self.cache.states, self.buffers):
            if state["attn_state"]:
                static.states.append(dict(state, attn_state=pair))
            else:
                static.states.append(dict(state, recurrent_state=pair[0], conv_state=pair[1]))

        def update(layer_idx, attn_state=None, recurrent_state=None, conv_state=None, **kwargs):
            pair = self.buffers[layer_idx]
            if attn_state:
                index = self.pos.remainder(pair[0].shape[-2])
                for dst, t in zip(pair, attn_state):
                    dst.index_copy_(-2, index, t)
            else:
                pair[0].copy_(recurrent_state)
                pair[1].copy_(conv_state)
            return static.states[layer_idx]

        static.update = update
        with ExitStack() as stack:
            # Only the captured step uses the static mask. The native prefill
            # keeps the model's original causal and sliding-window behavior.
            for layer in self.base.model.layers:
                attn = layer.self_attn
                window = getattr(attn, "sliding_window", None)
                if window:
                    name = "_update_causal_mask_for_sliding_window"
                    stack.callback(delattr, attn, name)
                    setattr(attn, name, lambda mask, x, cache, w=window: mask[..., :w])
                elif hasattr(attn, "dynamic_conv1d"):
                    def unpadded(module, args, kwargs):
                        kwargs["attention_mask"] = None
                        return args, kwargs
                    stack.callback(attn.register_forward_pre_hook(unpadded, with_kwargs=True).remove)
            stack.callback(setattr, self, "cache", self.cache)
            self.cache = static
            super()._capture(input_ids, position)
        # Undo both warmup steps and capture before the first real replay.
        self._stage(position)

    def _forward(self, input_ids=None, past_key_values=None, attention_mask=None, cache_position=None, **kwargs):
        kwargs.update(attention_mask=attention_mask, cache_position=cache_position)
        if (past_key_values is not self.cache or input_ids is None or input_ids.shape != (1, 1)
                or not self.cache.states or self.failed is not None):
            return self.original(input_ids=input_ids, past_key_values=past_key_values, **kwargs)
        position = self.length()
        if self._fresh and self.graph is not None:
            self._stage(position)
        before = self._request_replays
        result = super()._forward(input_ids=input_ids, past_key_values=past_key_values, **kwargs)
        if self._request_replays > before:
            self._set_length(position + 1)
            if self._request_replays == 1:
                # Release native prefill tensors. Growth reads the latest replayed state.
                for state, pair in zip(self.cache.states, self.buffers):
                    if state["attn_state"]:
                        state["attn_state"] = pair
                    else:
                        state["recurrent_state"], state["conv_state"] = pair
        return result
