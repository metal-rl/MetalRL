"""Concurrent multi-turn long-rollout engine with per-episode KV cache reuse."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from metalrl.config import RolloutConfig
from metalrl.env.base import Environment, EnvSession, StepResult
from metalrl.rollout.base import RolloutEngine
from metalrl.rollout.decoding import prefill_tokens, sample_with_logprob
from metalrl.types import PromptItem, Trajectory


def truncate_observation(text: str, max_chars: int) -> str:
    """Truncate long shell/tool output while preserving both head and tail context."""
    if len(text) <= max_chars:
        return text
    if max_chars < 64:
        return text[:max_chars]
    omitted = len(text) - max_chars
    marker = f"\n... [truncated {omitted} chars] ...\n"
    keep = max(1, max_chars - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail > 0 else "")


def default_format_observation(observation: str) -> str:
    """Wrap an environment observation in clear XML-style tags for the next assistant turn."""
    obs = observation.rstrip("\n")
    return f"\n<observation>\n{obs}\n</observation>\n"


@dataclass(slots=True)
class TurnRequest:
    """Single active episode's generation request for the current rollout turn."""

    episode_id: str
    prompt_id: str
    full_tokens: list[int]
    delta_tokens: list[int]
    max_new_tokens: int
    turn_index: int


@dataclass(slots=True)
class TurnOutput:
    """Model generation result for one assistant turn."""

    tokens: list[int]
    logprobs: list[float]
    text: str
    finished: bool


class TurnGenerator(ABC):
    """Generates one assistant turn for a batch of active multi-turn episodes."""

    @abstractmethod
    def generate_turn(
        self,
        requests: Sequence[TurnRequest],
        config: RolloutConfig,
    ) -> list[TurnOutput]:
        """Generate one assistant turn per request in `requests`."""

    def release_episode(self, episode_id: str) -> None:
        """Drop any per-episode KV/recurrent cache immediately upon episode termination."""
        del episode_id
        return None

    def release_cache(self) -> None:
        """Release all retained caches before entering the backward pass."""
        return None

    def sync_weights(self, weights: object) -> None:
        """Refresh weights if running disaggregated; no-op in colocated UMA."""
        del weights
        return None


@dataclass(slots=True)
class _CachedSlot:
    cache: Any
    cached_len: int


class MLXTurnGenerator(TurnGenerator):
    """MLX language-model turn generator with incremental per-episode KV cache reuse.

    When `reuse_kv_cache=True` (default), each active episode keeps a dedicated MLX KV/recurrent
    cache together with the exact `cached_len` prefix already ingested. On turn `k > 1`, only
    `req.full_tokens[cached_len:]` (the final assistant token from turn `k-1` plus new
    observation tokens) is prefilled — avoiding O(T^2) re-prefill while remaining bit-exact
    against full teacher-forcing logprobs.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        stop_strings: tuple[str, ...] = (),
        eos_token_ids: set[int] | None = None,
        reuse_kv_cache: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.stop_strings = tuple(s.lower() for s in stop_strings)
        self.reuse_kv_cache = reuse_kv_cache
        if eos_token_ids is not None:
            self.eos_token_ids = set(eos_token_ids)
        else:
            eos = getattr(tokenizer, "eos_token_id", None)
            self.eos_token_ids = (
                {eos} if isinstance(eos, int) else set(eos or [])
            )
        self._episode_caches: dict[str, _CachedSlot] = {}

    def _get_lm(self) -> Any:
        return getattr(self.model, "language_model", self.model)

    def _make_cache(self, lm: Any) -> Any:
        if hasattr(lm, "make_cache"):
            return lm.make_cache()
        try:
            from mlx_lm.models.cache import make_prompt_cache as lm_make_cache

            return lm_make_cache(lm)
        except ImportError:
            pass
        try:
            from mlx_vlm.models.cache import make_prompt_cache as vlm_make_cache

            return vlm_make_cache(lm)
        except ImportError:
            return None

    def _can_merge_caches(self, caches: Sequence[Any]) -> bool:
        if not caches or any(not isinstance(c, list) or not c for c in caches):
            return False
        n_layers = len(caches[0])
        if any(len(c) != n_layers for c in caches):
            return False
        return all(
            hasattr(layer_c, "merge") and hasattr(layer_c, "extract") and hasattr(layer_c, "filter")
            for layer_c in caches[0]
        )

    def _merge_layer_caches(self, caches: Sequence[list[Any]]) -> list[Any]:
        n_layers = len(caches[0])
        return [
            caches[0][layer].merge([c[layer] for c in caches])
            for layer in range(n_layers)
        ]

    def _extract_episode_cache(self, batch_cache: list[Any], idx: int) -> list[Any]:
        return [layer_c.extract(idx) for layer_c in batch_cache]

    def _filter_batch_cache(self, batch_cache: list[Any], keep_indices: mx.array) -> None:
        for layer_c in batch_cache:
            layer_c.filter(keep_indices)

    def _generate_one(
        self,
        lm: Any,
        req: TurnRequest,
        config: RolloutConfig,
        merged_stops: tuple[str, ...],
    ) -> TurnOutput:
        if req.max_new_tokens <= 0 or not req.full_tokens:
            return TurnOutput(tokens=[], logprobs=[], text="", finished=False)

        slot = self._episode_caches.get(req.episode_id) if self.reuse_kv_cache else None
        full_len = len(req.full_tokens)

        if slot is not None and 0 < slot.cached_len < full_len:
            cache = slot.cache
            in_tokens = req.full_tokens[slot.cached_len :]
        else:
            cache = self._make_cache(lm)
            in_tokens = req.full_tokens

        input_ids = mx.array([in_tokens], dtype=mx.int32)
        next_logits = prefill_tokens(
            lm,
            input_ids,
            cache,
            prefill_chunk_size=config.prefill_chunk_size,
        )
        cached_len = full_len

        comp_tokens: list[int] = []
        comp_lps: list[float] = []
        finished = False
        recent_text = ""

        cur_tokens, cur_lps = sample_with_logprob(
            next_logits,
            temperature=config.temperature,
            top_p=config.top_p,
        )
        mx.async_eval(cur_tokens, cur_lps)

        for step_idx in range(req.max_new_tokens):
            has_next = step_idx + 1 < req.max_new_tokens
            nxt_tokens: mx.array | None = None
            nxt_lps: mx.array | None = None
            if has_next:
                out = lm(cur_tokens[:, None], cache=cache)
                logits = out.logits if hasattr(out, "logits") else out
                nxt_tokens, nxt_lps = sample_with_logprob(
                    logits[:, -1, :],
                    temperature=config.temperature,
                    top_p=config.top_p,
                )
                mx.async_eval(nxt_tokens, nxt_lps)
                # `cur_tokens` has already been ingested into `cache`.
                cached_len += 1

            tid = int(cur_tokens[0].item())
            comp_tokens.append(tid)
            comp_lps.append(float(cur_lps[0].item()))

            if tid in self.eos_token_ids:
                finished = True
                break
            if merged_stops:
                piece = self.tokenizer.decode([tid], skip_special_tokens=False)
                recent_text = (recent_text + piece)[-64:].lower()
                if any(s in recent_text for s in merged_stops):
                    finished = True
                    break

            if not has_next:
                break
            assert nxt_tokens is not None and nxt_lps is not None
            cur_tokens, cur_lps = nxt_tokens, nxt_lps

        if self.reuse_kv_cache and cache is not None:
            self._episode_caches[req.episode_id] = _CachedSlot(cache=cache, cached_len=cached_len)
        else:
            del cache
        text = self.tokenizer.decode(comp_tokens, skip_special_tokens=True)
        return TurnOutput(tokens=comp_tokens, logprobs=comp_lps, text=text, finished=finished)

    def _generate_batched_cached(
        self,
        lm: Any,
        requests: Sequence[TurnRequest],
        config: RolloutConfig,
        merged_stops: tuple[str, ...],
    ) -> list[TurnOutput]:
        """Batched multi-turn decode merging per-episode caches with dynamic shrinking.

        Prefills only each episode's incremental token delta into its persistent cache, merges
        up to `max_batch_size` caches into a single left-padded batch cache, decodes with 1-step
        async prefetch, and extracts/filters each episode immediately upon termination so zero
        padding/junk tokens enter any episode's persistent KV cache.
        """
        results: list[TurnOutput | None] = [None] * len(requests)
        active_req_indices = [
            i for i, r in enumerate(requests) if r.max_new_tokens > 0 and r.full_tokens
        ]
        for i, r in enumerate(requests):
            if r.max_new_tokens <= 0 or not r.full_tokens:
                results[i] = TurnOutput(tokens=[], logprobs=[], text="", finished=False)

        if not active_req_indices:
            return [r for r in results if r is not None]

        max_b = (
            config.max_batch_size
            if config.max_batch_size is not None
            else len(active_req_indices)
        )

        for chunk_start in range(0, len(active_req_indices), max_b):
            chunk_indices = active_req_indices[chunk_start : chunk_start + max_b]
            chunk_reqs = [requests[i] for i in chunk_indices]
            if len(chunk_reqs) == 1:
                results[chunk_indices[0]] = self._generate_one(
                    lm, chunk_reqs[0], config, merged_stops
                )
                continue

            # 1. Incremental per-episode prefill (deduplicate identical Turn-1 prompts!)
            ep_caches: list[Any] = []
            ep_cached_lens: list[int] = []
            logits_list: list[mx.array] = []
            shared_turn1: dict[tuple[int, ...], tuple[Any, mx.array]] = {}
            for req in chunk_reqs:
                slot = self._episode_caches.pop(req.episode_id, None)
                full_len = len(req.full_tokens)
                if slot is not None and 0 < slot.cached_len < full_len:
                    c = slot.cache
                    in_toks = req.full_tokens[slot.cached_len :]
                    input_ids = mx.array([in_toks], dtype=mx.int32)
                    nl = prefill_tokens(
                        lm, input_ids, c, prefill_chunk_size=config.prefill_chunk_size
                    )
                else:
                    key = tuple(req.full_tokens)
                    cached_pair = shared_turn1.get(key)
                    if cached_pair is not None:
                        c, nl = cached_pair
                    else:
                        c = self._make_cache(lm)
                        input_ids = mx.array([req.full_tokens], dtype=mx.int32)
                        nl = prefill_tokens(
                            lm, input_ids, c, prefill_chunk_size=config.prefill_chunk_size
                        )
                        if self._can_merge_caches([c]):
                            shared_turn1[key] = (c, nl)
                ep_caches.append(c)
                ep_cached_lens.append(full_len)
                logits_list.append(nl)
            del shared_turn1

            if not self._can_merge_caches(ep_caches):
                # Restore caches and fall back cleanly if model cache lacks merge/extract/filter.
                for req, c, clen, nl in zip(
                    chunk_reqs, ep_caches, ep_cached_lens, logits_list, strict=True
                ):
                    self._episode_caches[req.episode_id] = _CachedSlot(cache=c, cached_len=clen)
                    del nl
                for idx, req in zip(chunk_indices, chunk_reqs, strict=True):
                    results[idx] = self._generate_one(lm, req, config, merged_stops)
                continue

            # 2. Merge into one batched left-padded cache and run 1-step async decode
            batch_cache = self._merge_layer_caches(ep_caches)
            del ep_caches
            next_logits = mx.concatenate(logits_list, axis=0)
            del logits_list

            live_orig_indices = list(chunk_indices)
            live_reqs = list(chunk_reqs)
            live_cached_lens = list(ep_cached_lens)
            live_comp_tokens: list[list[int]] = [[] for _ in live_reqs]
            live_comp_lps: list[list[float]] = [[] for _ in live_reqs]
            live_recent_text: list[str] = ["" for _ in live_reqs]

            max_steps = max(r.max_new_tokens for r in live_reqs)
            cur_tokens, cur_lps = sample_with_logprob(
                next_logits,
                temperature=config.temperature,
                top_p=config.top_p,
            )
            mx.async_eval(cur_tokens, cur_lps)
            del next_logits

            for _step_idx in range(max_steps):
                if not live_reqs:
                    break
                # Check if any live episode can take another step after this token.
                any_more_steps = any(
                    len(live_comp_tokens[k]) + 1 < live_reqs[k].max_new_tokens
                    for k in range(len(live_reqs))
                )
                nxt_tokens: mx.array | None = None
                nxt_lps: mx.array | None = None
                if any_more_steps:
                    out = lm(cur_tokens[:, None], cache=batch_cache)
                    logits = out.logits if hasattr(out, "logits") else out
                    nxt_tokens, nxt_lps = sample_with_logprob(
                        logits[:, -1, :],
                        temperature=config.temperature,
                        top_p=config.top_p,
                    )
                    mx.async_eval(nxt_tokens, nxt_lps)
                    for k in range(len(live_cached_lens)):
                        live_cached_lens[k] += 1

                tok_list = cur_tokens.tolist()
                lp_list = cur_lps.tolist()

                keep_positions: list[int] = []
                for k, req in enumerate(live_reqs):
                    tid = int(tok_list[k])
                    live_comp_tokens[k].append(tid)
                    live_comp_lps[k].append(float(lp_list[k]))

                    done_now = False
                    reached_stop = False
                    if tid in self.eos_token_ids:
                        done_now = True
                        reached_stop = True
                    elif merged_stops:
                        piece = self.tokenizer.decode([tid], skip_special_tokens=False)
                        live_recent_text[k] = (live_recent_text[k] + piece)[-64:].lower()
                        if any(s in live_recent_text[k] for s in merged_stops):
                            done_now = True
                            reached_stop = True
                    if not done_now and len(live_comp_tokens[k]) >= req.max_new_tokens:
                        done_now = True

                    if done_now:
                        ep_cache = self._extract_episode_cache(batch_cache, k)
                        self._episode_caches[req.episode_id] = _CachedSlot(
                            cache=ep_cache,
                            cached_len=live_cached_lens[k],
                        )
                        text = self.tokenizer.decode(live_comp_tokens[k], skip_special_tokens=True)
                        results[live_orig_indices[k]] = TurnOutput(
                            tokens=live_comp_tokens[k],
                            logprobs=live_comp_lps[k],
                            text=text,
                            finished=reached_stop,
                        )
                    else:
                        keep_positions.append(k)

                if not keep_positions or not any_more_steps:
                    break

                assert nxt_tokens is not None and nxt_lps is not None
                if len(keep_positions) < len(live_reqs):
                    keep_arr = mx.array(keep_positions, dtype=mx.int32)
                    self._filter_batch_cache(batch_cache, keep_arr)
                    nxt_tokens = nxt_tokens[keep_arr]
                    nxt_lps = nxt_lps[keep_arr]
                    live_orig_indices = [live_orig_indices[k] for k in keep_positions]
                    live_reqs = [live_reqs[k] for k in keep_positions]
                    live_cached_lens = [live_cached_lens[k] for k in keep_positions]
                    live_comp_tokens = [live_comp_tokens[k] for k in keep_positions]
                    live_comp_lps = [live_comp_lps[k] for k in keep_positions]
                    live_recent_text = [live_recent_text[k] for k in keep_positions]

                cur_tokens, cur_lps = nxt_tokens, nxt_lps

            del batch_cache

        return [
            r if r is not None else TurnOutput(tokens=[], logprobs=[], text="", finished=False)
            for r in results
        ]

    def generate_turn(
        self,
        requests: Sequence[TurnRequest],
        config: RolloutConfig,
    ) -> list[TurnOutput]:
        lm = self._get_lm()
        if hasattr(lm, "eval"):
            lm.eval()
        merged_stops = tuple(
            dict.fromkeys((*self.stop_strings, *(s.lower() for s in config.stop_strings)))
        )

        # Fast batched path when stateless and a group shares identical prompt lengths.
        if not self.reuse_kv_cache and len(requests) > 1:
            return self._generate_batched_stateless(lm, requests, config, merged_stops)

        if self.reuse_kv_cache and len(requests) > 1:
            return self._generate_batched_cached(lm, requests, config, merged_stops)

        return [self._generate_one(lm, req, config, merged_stops) for req in requests]

    def _generate_batched_stateless(
        self,
        lm: Any,
        requests: Sequence[TurnRequest],
        config: RolloutConfig,
        merged_stops: tuple[str, ...],
    ) -> list[TurnOutput]:
        results: list[TurnOutput | None] = [None] * len(requests)
        by_len: dict[int, list[int]] = {}
        for idx, req in enumerate(requests):
            by_len.setdefault(len(req.full_tokens), []).append(idx)

        max_b = config.max_batch_size or len(requests)
        for indices in by_len.values():
            for start in range(0, len(indices), max_b):
                chunk_idx = indices[start : start + max_b]
                if len(chunk_idx) == 1:
                    i0 = chunk_idx[0]
                    results[i0] = self._generate_one(lm, requests[i0], config, merged_stops)
                    continue

                chunk_reqs = [requests[i] for i in chunk_idx]
                max_steps = max((r.max_new_tokens for r in chunk_reqs), default=0)
                if max_steps <= 0:
                    for i in chunk_idx:
                        results[i] = TurnOutput(tokens=[], logprobs=[], text="", finished=False)
                    continue

                batched_ids = mx.array([r.full_tokens for r in chunk_reqs], dtype=mx.int32)
                cache = self._make_cache(lm)
                next_logits = prefill_tokens(
                    lm,
                    batched_ids,
                    cache,
                    prefill_chunk_size=config.prefill_chunk_size,
                )
                b_size = len(chunk_reqs)
                comp_tokens: list[list[int]] = [[] for _ in range(b_size)]
                comp_lps: list[list[float]] = [[] for _ in range(b_size)]
                finished = [r.max_new_tokens <= 0 for r in chunk_reqs]
                recent_text = [""] * b_size

                for step_i in range(max_steps):
                    tokens, lps = sample_with_logprob(
                        next_logits,
                        temperature=config.temperature,
                        top_p=config.top_p,
                    )
                    mx.eval(tokens, lps)
                    tok_list = tokens.tolist()
                    lp_list = lps.tolist()

                    all_done = True
                    for j, req in enumerate(chunk_reqs):
                        if finished[j]:
                            continue
                        if step_i >= req.max_new_tokens:
                            finished[j] = True
                            continue
                        tid = int(tok_list[j])
                        comp_tokens[j].append(tid)
                        comp_lps[j].append(float(lp_list[j]))
                        if tid in self.eos_token_ids:
                            finished[j] = True
                            continue
                        if merged_stops:
                            piece = self.tokenizer.decode([tid], skip_special_tokens=False)
                            recent_text[j] = (recent_text[j] + piece)[-64:].lower()
                            if any(s in recent_text[j] for s in merged_stops):
                                finished[j] = True
                                continue
                        if step_i + 1 < req.max_new_tokens:
                            all_done = False

                    if all_done:
                        break

                    out = lm(tokens[:, None], cache=cache)
                    logits = out.logits if hasattr(out, "logits") else out
                    next_logits = logits[:, -1, :]

                del cache, next_logits
                for j, orig_idx in enumerate(chunk_idx):
                    text = self.tokenizer.decode(comp_tokens[j], skip_special_tokens=True)
                    results[orig_idx] = TurnOutput(
                        tokens=comp_tokens[j],
                        logprobs=comp_lps[j],
                        text=text,
                        finished=finished[j],
                    )

        return [r if r is not None else TurnOutput([], [], "", False) for r in results]

    def release_episode(self, episode_id: str) -> None:
        if episode_id in self._episode_caches:
            del self._episode_caches[episode_id]

    def release_cache(self) -> None:
        self._episode_caches.clear()
        lm = self._get_lm()
        if hasattr(lm, "pop") and "_head_projection_cache" in lm:
            lm.pop("_head_projection_cache")
        mx.clear_cache()


@dataclass(slots=True)
class _EpisodeState:
    episode_id: str
    prompt: PromptItem
    group_index: int
    session: EnvSession | None = None
    full_tokens: list[int] = field(default_factory=list)
    delta_tokens: list[int] = field(default_factory=list)
    completion_tokens: list[int] = field(default_factory=list)
    old_logprobs: list[float] = field(default_factory=list)
    loss_mask: list[float] = field(default_factory=list)
    transcript_parts: list[str] = field(default_factory=list)
    num_turns: int = 0
    done: bool = False
    truncated: bool = False
    timed_out: bool = False
    error: str | None = None
    cumulative_step_reward: float = 0.0
    final_reward: float | None = None
    start_time: float = 0.0
    gen_seconds: float = 0.0
    env_seconds: float = 0.0
    verify_seconds: float = 0.0
    total_seconds: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


class AgentRolloutEngine(RolloutEngine):
    """Concurrent multi-turn RL rollout engine with strict token masking and timeout isolation.

    Orchestrates `len(prompts) * config.group_size` interactive environment episodes:
    - Runs environment setup, shell/sandbox stepping, and final evaluation concurrently on CPU
      threads bounded by `config.max_concurrent_envs`.
    - Enforces `config.max_turns`, `config.max_total_tokens`, `config.turn_timeout_seconds`,
      and `config.episode_timeout_seconds`.
    - Tracks exact per-token `loss_mask` (`1.0` for policy tokens, `0.0` for env observations)
      so policy gradients never train on environment stdout.
    - Guarantees `session.close()` cleanup for every session even on errors or timeouts.
    """

    def __init__(
        self,
        turn_generator: TurnGenerator,
        environment: Environment,
        tokenizer: Any,
        *,
        format_observation: Callable[[str], str] = default_format_observation,
        evaluate_on_end: bool = True,
        batch_coalesce_seconds: float = 0.015,
    ) -> None:
        self.turn_generator = turn_generator
        self.environment = environment
        self.tokenizer = tokenizer
        self.format_observation = format_observation
        self.evaluate_on_end = evaluate_on_end
        self.batch_coalesce_seconds = max(0.0, float(batch_coalesce_seconds))

    def _init_episode(self, ep: _EpisodeState, config: RolloutConfig) -> None:
        ep.start_time = time.perf_counter()
        ep.full_tokens = list(ep.prompt.prompt_tokens)
        ep.delta_tokens = list(ep.prompt.prompt_tokens)
        t0 = time.perf_counter()
        try:
            ep.session = self.environment.create_session(ep.prompt)
            init_obs = ep.session.reset()
            if init_obs:
                obs_text = self.format_observation(
                    truncate_observation(init_obs, config.env_obs_max_chars)
                )
                obs_toks = _encode_text(self.tokenizer, obs_text)
                if config.max_total_tokens is not None:
                    avail = max(0, config.max_total_tokens - len(ep.full_tokens))
                    obs_toks = obs_toks[:avail]
                if obs_toks:
                    ep.full_tokens.extend(obs_toks)
                    ep.delta_tokens.extend(obs_toks)
                    ep.completion_tokens.extend(obs_toks)
                    ep.old_logprobs.extend([0.0] * len(obs_toks))
                    ep.loss_mask.extend([0.0] * len(obs_toks))
                    ep.transcript_parts.append(obs_text)
        except Exception as exc:  # noqa: BLE001
            ep.error = f"init_error: {exc}"
            ep.done = True
            ep.truncated = True
        finally:
            ep.env_seconds += time.perf_counter() - t0

    def _step_episode(
        self,
        ep: _EpisodeState,
        action_text: str,
    ) -> StepResult:
        assert ep.session is not None
        return ep.session.step(action_text)

    def _evaluate_episode(self, ep: _EpisodeState) -> float:
        t0 = time.perf_counter()
        try:
            if ep.session is None:
                return ep.cumulative_step_reward
            if self.evaluate_on_end:
                score = float(ep.session.evaluate())
                return score + ep.cumulative_step_reward
            return ep.cumulative_step_reward
        except Exception as exc:  # noqa: BLE001
            ep.info["eval_error"] = str(exc)
            return ep.cumulative_step_reward
        finally:
            ep.verify_seconds += time.perf_counter() - t0

    def _close_episode(self, ep: _EpisodeState) -> None:
        self.turn_generator.release_episode(ep.episode_id)
        if ep.session is not None:
            try:
                ep.session.close()
            except Exception:  # noqa: BLE001
                pass
            ep.session = None

    def _evaluate_and_close_episode(self, ep: _EpisodeState) -> float:
        try:
            return self._evaluate_episode(ep)
        finally:
            self._close_episode(ep)

    def generate(
        self,
        prompts: Sequence[PromptItem],
        config: RolloutConfig,
    ) -> list[Trajectory]:
        episodes: list[_EpisodeState] = []
        for p_idx, prompt in enumerate(prompts):
            for g_idx in range(config.group_size):
                episodes.append(
                    _EpisodeState(
                        episode_id=f"{prompt.prompt_id}__p{p_idx}_g{g_idx}",
                        prompt=prompt,
                        group_index=g_idx,
                    )
                )

        if not episodes:
            return []

        max_workers = max(1, min(config.max_concurrent_envs, len(episodes)))
        max_gpu_batch = (
            config.max_batch_size if config.max_batch_size is not None else len(episodes)
        )
        pool = ThreadPoolExecutor(max_workers=max_workers)

        # Event-driven continuous loop:
        # pending maps Future -> (kind, ep, started_at, deadline_at)
        pending: dict[Future[Any], tuple[str, _EpisodeState, float, float]] = {}
        ready: list[_EpisodeState] = []

        def _submit_eval(ep: _EpisodeState) -> None:
            ep.done = True
            self.turn_generator.release_episode(ep.episode_id)
            now_t = time.perf_counter()
            fut = pool.submit(self._evaluate_and_close_episode, ep)
            pending[fut] = ("eval", ep, now_t, now_t + config.episode_timeout_seconds)

        def _finish_eval(ep: _EpisodeState, reward: float) -> None:
            ep.final_reward = float(reward)
            if ep.truncated and config.overlong_penalty != 0.0:
                ep.final_reward -= abs(config.overlong_penalty)
            ep.total_seconds = time.perf_counter() - ep.start_time

        def _handle_completed_future(
            fut: Future[Any],
            kind: str,
            ep: _EpisodeState,
            started_at: float,
        ) -> None:
            now_t = time.perf_counter()
            if kind == "init":
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001
                    ep.error = f"init_error: {exc}"
                    ep.truncated = True
                    ep.done = True
                if ep.done:
                    _submit_eval(ep)
                else:
                    ready.append(ep)
                return

            if kind == "step":
                ep.env_seconds += now_t - started_at
                try:
                    res: StepResult = fut.result()
                except Exception as exc:  # noqa: BLE001
                    ep.truncated = True
                    ep.error = f"step_error: {exc}"
                    _submit_eval(ep)
                    return

                ep.cumulative_step_reward += float(res.reward)
                if res.info:
                    ep.info.update(res.info)

                if res.done:
                    _submit_eval(ep)
                    return
                if ep.num_turns >= config.max_turns:
                    ep.truncated = True
                    _submit_eval(ep)
                    return

                obs_text = self.format_observation(
                    truncate_observation(res.observation, config.env_obs_max_chars)
                )
                obs_toks = _encode_text(self.tokenizer, obs_text)
                hit_cap = False
                if config.max_total_tokens is not None:
                    avail = max(0, config.max_total_tokens - len(ep.full_tokens))
                    if avail <= 0:
                        ep.truncated = True
                        _submit_eval(ep)
                        return
                    if len(obs_toks) > avail:
                        obs_toks = obs_toks[:avail]
                        hit_cap = True
                if obs_toks:
                    ep.full_tokens.extend(obs_toks)
                    ep.delta_tokens = list(obs_toks)
                    ep.completion_tokens.extend(obs_toks)
                    ep.old_logprobs.extend([0.0] * len(obs_toks))
                    ep.loss_mask.extend([0.0] * len(obs_toks))
                    ep.transcript_parts.append(obs_text)
                if hit_cap or (
                    config.max_total_tokens is not None
                    and len(ep.full_tokens) >= config.max_total_tokens
                ):
                    ep.truncated = True
                    _submit_eval(ep)
                else:
                    ready.append(ep)
                return

            # kind == "eval"
            try:
                score = float(fut.result())
            except Exception as exc:  # noqa: BLE001
                ep.info["eval_error"] = str(exc)
                score = ep.cumulative_step_reward
            _finish_eval(ep, score)

        def _drain_pending() -> None:
            now_t = time.perf_counter()
            completed = [f for f in pending if f.done()]
            for f in completed:
                kind, ep, started_at, _ = pending.pop(f)
                _handle_completed_future(f, kind, ep, started_at)

            timed_out = [
                f for f, (_, _, _, deadline) in pending.items() if now_t >= deadline
            ]
            for f in timed_out:
                kind, ep, started_at, _ = pending.pop(f)
                if kind == "init":
                    ep.timed_out = True
                    ep.truncated = True
                    ep.error = "init_timeout"
                    _submit_eval(ep)
                elif kind == "step":
                    ep.env_seconds += now_t - started_at
                    ep.timed_out = True
                    ep.truncated = True
                    ep.error = "turn_timeout"
                    _submit_eval(ep)
                else:
                    ep.info["eval_error"] = "eval_timeout"
                    _finish_eval(ep, ep.cumulative_step_reward)

        try:
            # Submit all environment initializations concurrently without blocking GPU on stragglers
            t_init = time.perf_counter()
            for ep in episodes:
                ep.start_time = t_init
                fut = pool.submit(self._init_episode, ep, config)
                pending[fut] = ("init", ep, t_init, t_init + config.episode_timeout_seconds)

            while ready or pending:
                _drain_pending()

                if not ready:
                    if not pending:
                        break
                    now_t = time.perf_counter()
                    next_dl = min(dl for _, _, _, dl in pending.values())
                    wait_s = max(0.005, min(0.05, next_dl - now_t))
                    wait(list(pending.keys()), timeout=wait_s, return_when=FIRST_COMPLETED)
                    continue

                # Short coalesce window so peer envs that finish within a few ms batch together
                # without waiting for slow stragglers.
                if (
                    self.batch_coalesce_seconds > 0.0
                    and len(ready) < max_gpu_batch
                    and any(k in ("init", "step") for k, _, _, _ in pending.values())
                ):
                    coalesce_end = time.perf_counter() + self.batch_coalesce_seconds
                    while len(ready) < max_gpu_batch:
                        env_futs = [
                            f for f, (k, _, _, _) in pending.items() if k in ("init", "step")
                        ]
                        rem = coalesce_end - time.perf_counter()
                        if not env_futs or rem <= 0.0:
                            break
                        wait(env_futs, timeout=rem, return_when=FIRST_COMPLETED)
                        _drain_pending()

                # Pop up to `max_gpu_batch` ready episodes for GPU decoding
                batch_eps: list[_EpisodeState] = []
                requests: list[TurnRequest] = []
                now_t = time.perf_counter()
                while ready and len(batch_eps) < max_gpu_batch:
                    ep = ready.pop(0)
                    if ep.done:
                        continue
                    if (now_t - ep.start_time) >= config.episode_timeout_seconds:
                        ep.timed_out = True
                        ep.truncated = True
                        ep.error = "episode_timeout"
                        _submit_eval(ep)
                        continue
                    max_new = config.max_new_tokens
                    if config.max_total_tokens is not None:
                        remaining = config.max_total_tokens - len(ep.full_tokens)
                        if remaining <= 0:
                            ep.truncated = True
                            _submit_eval(ep)
                            continue
                        max_new = min(max_new, remaining)

                    batch_eps.append(ep)
                    requests.append(
                        TurnRequest(
                            episode_id=ep.episode_id,
                            prompt_id=ep.prompt.prompt_id,
                            full_tokens=list(ep.full_tokens),
                            delta_tokens=list(ep.delta_tokens),
                            max_new_tokens=max_new,
                            turn_index=ep.num_turns + 1,
                        )
                    )

                if not batch_eps:
                    continue

                # GPU decode runs concurrently with any in-flight slow CPU/Podman sandboxes!
                gen_t0 = time.perf_counter()
                outputs = self.turn_generator.generate_turn(requests, config)
                gen_dt = time.perf_counter() - gen_t0
                per_ep_gen_dt = gen_dt / max(1, len(batch_eps))

                step_now = time.perf_counter()
                for ep, out in zip(batch_eps, outputs, strict=True):
                    ep.gen_seconds += per_ep_gen_dt
                    ep.num_turns += 1
                    ep.full_tokens.extend(out.tokens)
                    ep.completion_tokens.extend(out.tokens)
                    ep.old_logprobs.extend(out.logprobs)
                    ep.loss_mask.extend([1.0] * len(out.tokens))
                    ep.delta_tokens = []
                    ep.transcript_parts.append(out.text)

                    if config.max_total_tokens is not None and (
                        len(ep.full_tokens) >= config.max_total_tokens
                    ):
                        ep.truncated = True
                        _submit_eval(ep)
                        continue

                    if ep.session is None:
                        _submit_eval(ep)
                        continue

                    rem_ep = max(
                        0.05, config.episode_timeout_seconds - (step_now - ep.start_time)
                    )
                    dl = step_now + min(config.turn_timeout_seconds, rem_ep)
                    fut = pool.submit(self._step_episode, ep, out.text)
                    pending[fut] = ("step", ep, step_now, dl)

        finally:
            # Guaranteed parallel cleanup of any still-open sessions (e.g. timed-out stragglers)
            cleanup_futures = [
                pool.submit(self._close_episode, ep) for ep in episodes if ep.session is not None
            ]
            for fut in cleanup_futures:
                try:
                    fut.result(timeout=30.0)
                except Exception:  # noqa: BLE001
                    pass
            pool.shutdown(wait=False, cancel_futures=True)

        trajectories: list[Trajectory] = []
        for ep in episodes:
            if ep.final_reward is None:
                ep.final_reward = ep.cumulative_step_reward
                if ep.truncated and config.overlong_penalty != 0.0:
                    ep.final_reward -= abs(config.overlong_penalty)
            if ep.total_seconds <= 0.0:
                ep.total_seconds = time.perf_counter() - ep.start_time
            meta: dict[str, Any] = {
                "episode_id": ep.episode_id,
                "timed_out": ep.timed_out,
                "env_info": ep.info,
            }
            if ep.error:
                meta["error"] = ep.error
            trajectories.append(
                Trajectory(
                    prompt_id=ep.prompt.prompt_id,
                    prompt_tokens=list(ep.prompt.prompt_tokens),
                    completion_tokens=ep.completion_tokens,
                    completion_text="".join(ep.transcript_parts),
                    old_logprobs=ep.old_logprobs,
                    reward=ep.final_reward,
                    finished=not ep.truncated,
                    metadata=meta,
                    loss_mask=ep.loss_mask,
                    num_turns=max(1, ep.num_turns),
                    truncated=ep.truncated,
                    env_reward=ep.final_reward,
                    timing={
                        "gen_seconds": ep.gen_seconds,
                        "env_seconds": ep.env_seconds,
                        "verify_seconds": ep.verify_seconds,
                        "total_seconds": ep.total_seconds,
                    },
                )
            )

        return trajectories

    def sync_weights(self, weights: object) -> None:
        self.turn_generator.sync_weights(weights)

    def release_cache(self) -> None:
        self.turn_generator.release_cache()
