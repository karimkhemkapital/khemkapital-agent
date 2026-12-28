"""Adaptateur mono-modèle unifié (``TextHarness``) partageant décodeur CUDA, attention neuronale et membrane.

Chemin:
    CLI (--harness) / hôte Python -> RoleEngine.get_harness() / TextHarness.from_role_engine()
        -> residency.hold() -> NeuronAttentionController.prepare_budget(role_uncertainty)
        -> SafeResidentDecode / JetDecode -> Feedback.generation(role, receipt, elapsed=...)

Contrats:
    - Le modèle doit être en mode ``eval()``; une seule requête non paddée sur le device du modèle.
    - En cas d'exception, ``decoder.forget()`` efface l'état partiel et signale ``runtime(failed=True)`` au bus Feedback.
    - Mesure et transmet ``elapsed`` (``time.monotonic()``) afin d'alimenter ``latency_p90_s`` pour l'arbitrage économique.

Math:
    - needed_tokens = len(prompt_tokens) + (max_new_tokens si défini sinon 1).
    - Budget neuronal piloté par ``membrane.role_uncertainty(role)`` avant la capture du graphe.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
import time

from core.graph_decode import (
    VERSION,
    ResidentDecode,
    precompute_nested_absmax,
)
from core.runtime import infer_attention_kind

__all__ = [
    "VERSION",
    "Generation",
    "ResidentDecode",
    "TextHarness",
    "precompute_nested_absmax",
]


@dataclass(frozen=True)
class Generation:
    """The original Transformers output and a snapshot of the decoder counters."""

    output: object
    prompt_tokens: int
    cached_tokens: int
    receipt: dict

    @property
    def new_ids(self):
        sequences = getattr(self.output, "sequences", self.output)
        return sequences[:, self.prompt_tokens :]


class TextHarness:
    """One adapter per model. The host owns the model, tokenizer and request routing.

    Expects a single unpadded prompt on the same CUDA device as the fixed model.
    The caller selects the generation budget. No adapter-level context cap.
    """

    def __init__(self, model, *, neuron_attention=None, membrane=None, decoder=None):
        from core.engine import SafeResidentDecode

        if model.training:
            raise ValueError("Call model.eval() before attaching the inference harness")
        self.model = model
        self.membrane = membrane
        attn = infer_attention_kind(getattr(model, "config", None)) if hasattr(model, "config") else None
        if decoder is not None:
            self.decoder = decoder
        elif attn is not None:
            self.decoder = SafeResidentDecode(model, attention_kind=attn)
        else:
            self.decoder = ResidentDecode(model)
        self.neuron_attn_ctrl = None
        if neuron_attention is not None:
            from core.neuron_attention import NeuronAttentionController, NeuronAttentionRouter

            if isinstance(neuron_attention, NeuronAttentionController):
                self.neuron_attn_ctrl = neuron_attention
            else:
                router = (
                    neuron_attention
                    if isinstance(neuron_attention, NeuronAttentionRouter)
                    else NeuronAttentionRouter(model, neuron_attention)
                )
                self.neuron_attn_ctrl = NeuronAttentionController(router, membrane=membrane)
        self._lock = Lock()

    @classmethod
    def from_role_engine(cls, engine, role: str) -> TextHarness:
        """Bind a ``TextHarness`` view to an already-loaded role inside ``RoleEngine``."""
        from core.runtime import Role

        key = role.value if isinstance(role, Role) else str(role)
        handle = engine._handles.get(key)
        if handle is None:
            raise KeyError(f"Role {key!r} is not currently resident in RoleEngine")
        h = cls.__new__(cls)
        h._feedback = getattr(engine, "feedback", None)
        h._role = key
        h._engine = engine
        h.model = handle.model
        h.membrane = engine.membrane
        h.decoder = handle.decoder
        h.neuron_attn_ctrl = handle.neuron_attn_ctrl
        h._lock = Lock()
        return h

    def generate(
        self,
        input_ids,
        *,
        max_new_tokens: int | None = None,
        scope: str | None = None,
        segment: int | None = None,
        cancel_event=None,
        step=None,
        on_token=None,
        **generation,
    ):
        """Pass full prompt IDs on every call. Use a stable, isolated reuse scope.

        Supports both bounded ``max_new_tokens > 0`` and unbounded ``max_new_tokens=None``
        decoding over Khemkapital Agent CUDA Graph + optional ``NeuronAttentionController``.
        """
        import torch
        from core.engine import _generate_unbounded_graph, _resolve_eos_ids

        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]:
            raise ValueError("Expected a single non-empty prompt of shape [1, length]")
        if max_new_tokens is not None and (type(max_new_tokens) is not int or max_new_tokens <= 0):
            raise ValueError("max_new_tokens must be a positive integer or None")
        if segment is not None and (type(segment) is not int or segment < 0):
            raise ValueError("segment must be a nonnegative integer or None")
        if scope is not None and (not isinstance(scope, str) or not scope):
            raise ValueError("Use a nonempty scope or None to disable prefix reuse")
        if self.model.training:
            raise ValueError("The resident model must remain in evaluation mode")
        if input_ids.device != self.model.device:
            raise ValueError("Move the prompt to the model device before generation")
        options = generation.get("generation_config", self.model.generation_config)
        for name in ("num_beams", "num_return_sequences"):
            if generation.get(name, getattr(options, name, 1)) not in (None, 1):
                raise ValueError("This adapter tracks one sequence per request")
        for name in (
            "past_key_values",
            "attention_mask",
            "position_ids",
            "inputs_embeds",
            "cache_position",
            "use_cache",
            "assistant_model",
            "cache_implementation",
            "prefill_chunk_size",
            "disable_compile",
        ):
            if name in generation:
                raise ValueError(f"{name} is managed by the single-sequence adapter")

        tokens = input_ids[0].tolist()
        key = sha256(scope.encode("utf-8")).hexdigest() if scope is not None else None
        device = (
            torch.cuda.device(input_ids.device) if input_ids.is_cuda else nullcontext()
        )
        engine = getattr(self, "_engine", None)
        role = getattr(self, "_role", "HARNESS")
        hold = nullcontext()
        started = time.monotonic()
        if engine is not None:
            handle = engine._handles.get(role)
            if handle is None or handle.decoder is not self.decoder or handle.model is not self.model:
                raise RuntimeError("Resident model changed, request a new harness")
            hold = engine.residency.hold(role, needed_tokens=len(tokens) + (max_new_tokens or 1),
                                         cancel_event=cancel_event, kv_granule=self.decoder.granule,
                                         attribution=engine.residency._slots[role].attribution)
        with self._lock, device, torch.inference_mode(), hold:
            if engine is not None and engine._handles.get(role) is not handle:
                raise RuntimeError("Resident model changed during admission")
            if engine is not None:
                self.neuron_attn_ctrl = handle.neuron_attn_ctrl
            decoder = self.decoder
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Request cancelled before prefill")
                na_changed = False
                if self.neuron_attn_ctrl is not None:
                    unc = self.membrane.role_uncertainty(role) if self.membrane is not None else 0.0
                    na_changed = self.neuron_attn_ctrl.prepare_budget(unc)
                    if na_changed:
                        decoder.forget()
                eff_seg = segment
                if eff_seg is None:
                    eff_seg = max(64, int(getattr(decoder, "granule", decoder.GRANULE)))
                needed = len(tokens) + (max_new_tokens if max_new_tokens is not None else 1)
                decoder.prepare(key, tokens, needed=needed)
                if not hasattr(decoder, "attention_kind") and any(
                    getattr(layer, "is_sliding", False)
                    for layer in decoder.cache.layers
                ):
                    raise ValueError(
                        "Sliding-window rollback requires a model-specific adapter"
                    )
                if self.neuron_attn_ctrl is not None:
                    self.neuron_attn_ctrl.attach()
                try:
                    if max_new_tokens is None:
                        eos_ids = _resolve_eos_ids(self.model, None)
                        sequences = _generate_unbounded_graph(
                            self.model,
                            input_ids,
                            decoder,
                            eff_seg,
                            eos_ids,
                            cancel_event=cancel_event,
                            do_sample=bool(generation.get("do_sample", False)),
                            temperature=float(generation.get("temperature", 1.0)),
                            on_token=on_token,
                        )
                        output = sequences
                    else:
                        with decoder:
                            decoder.prefill(
                                input_ids, eff_seg, cancel_event=cancel_event, step=step
                            )
                            if cancel_event is not None and cancel_event.is_set():
                                raise InterruptedError("Request cancelled before generation")
                            output = self.model.generate(
                                input_ids=input_ids,
                                attention_mask=torch.ones_like(input_ids),
                                past_key_values=decoder.cache,
                                max_new_tokens=max_new_tokens,
                                use_cache=True,
                                cache_implementation=None,
                                prefill_chunk_size=None,
                                disable_compile=True,
                                **generation,
                            )
                            sequences = getattr(output, "sequences", output)
                finally:
                    if self.neuron_attn_ctrl is not None:
                        self.neuron_attn_ctrl.detach()
                cached = decoder.finish(sequences[0].tolist())
                receipt = dict(
                    decoder.receipt,
                    resident_bytes=decoder.nbytes(),
                    mode=("khemkapital_agent_graph_neuron_attention" if self.neuron_attn_ctrl is not None else "khemkapital_agent_graph"),
                )
                if self.neuron_attn_ctrl is not None:
                    self.neuron_attn_ctrl.record_turn(int(sequences.shape[1] - len(tokens)))
                    receipt["neuron_attention"] = self.neuron_attn_ctrl.router.stats()
                    receipt["neuron_attention_recaptured"] = bool(na_changed)
                    receipt["neuron_attention_flops"] = self.neuron_attn_ctrl.measure_flops_ratio()
                    receipt["role_uncertainty"] = unc
                if self.membrane is not None:
                    if self.neuron_attn_ctrl is not None:
                        self.membrane.record_neuron_budget(
                            role, unc, self.neuron_attn_ctrl.measure_flops_ratio(), bool(receipt.get("captured"))
                        )
                    self.membrane.record_role_cache(
                        role,
                        kv_tokens=cached,
                        capacity=decoder.capacity,
                        prefix_digest=(key or "")[:16],
                    )
                if engine is not None:
                    engine.residency.update_slot_kv(role, kv_capacity_tokens=decoder.capacity, kv_bytes=decoder.nbytes())
                    self._feedback = getattr(engine, "feedback", None)
                if getattr(self, "_feedback", None):
                    self._feedback.generation(role, receipt, elapsed=time.monotonic() - started)
                return Generation(output, len(tokens), cached, receipt)
            except BaseException as exc:
                # No partial transcript from a failed call may become a later prompt.
                decoder.forget()
                if engine is not None:
                    engine.residency.update_slot_kv(role, kv_capacity_tokens=0, kv_bytes=0)
                    if getattr(engine, "feedback", None) and isinstance(exc, Exception) and not isinstance(exc, InterruptedError):
                        engine.feedback.runtime(role, {"error": type(exc).__name__}, failed=True)
                raise

    def forget(self):
        """Release the graph and cache before replacing weights or unloading the model."""
        with self._lock:
            self.decoder.forget()
