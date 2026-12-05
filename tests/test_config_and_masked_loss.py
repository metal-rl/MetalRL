from pathlib import Path

import mlx.core as mx
import pytest

from metalrl.cli import main as cli_main
from metalrl.config import EnvConfig, OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.loss import chunked_rlvr_head_backward, rlvr_policy_loss_with_metrics
from metalrl.rollout import slice_trajectory_for_training
from metalrl.types import Trajectory


def test_train_config_roundtrip_toml_json_yaml(tmp_path: Path) -> None:
    cfg = TrainConfig(
        model_path="test/model",
        loss_type="dapo",
        loss_reduction="token",
        prompts_per_step=4,
        max_train_seq_len=8192,
        num_steps=25,
        rollout=RolloutConfig(
            group_size=4,
            max_new_tokens=512,
            max_total_tokens=8192,
            max_turns=10,
            max_batch_size=2,
            max_concurrent_envs=6,
            prefill_chunk_size=1024,
            kv_cache_bits=8,
            stop_strings=("</bash>", "</done>"),
            mask_truncated=True,
            overlong_penalty=0.25,
        ),
        env=EnvConfig(
            env_type="terminal_bench",
            runtime="local",
            tasks_dir="/tmp/tasks",
            task_ids=("task_a", "task_b"),
            max_concurrent_sandboxes=6,
            command_timeout_seconds=15.0,
        ),
        optimizer=OptimizerConfig(
            muon_lr=2e-5,
            adamw_lr=3e-6,
            freeze_patterns=("ngram", "ple", "vision"),
        ),
    )

    for ext in (".toml", ".json", ".yaml"):
        path = tmp_path / f"cfg{ext}"
        cfg.to_file(path)
        loaded = TrainConfig.from_file(path, validate=True)
        assert loaded == cfg


def test_train_config_validation_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="Unknown TrainConfig"):
        TrainConfig.from_dict({"nonexistent_field": 123})

    with pytest.raises(ValueError, match="Unknown RolloutConfig"):
        TrainConfig.from_dict({"rollout": {"bogus": 1}})

    with pytest.raises(ValueError, match="max_turns"):
        TrainConfig(rollout=RolloutConfig(max_turns=0)).validate()

    with pytest.raises(ValueError, match="max_concurrent_envs"):
        TrainConfig(rollout=RolloutConfig(max_concurrent_envs=0)).validate()

    with pytest.raises(ValueError, match="max_train_seq_len"):
        TrainConfig(max_train_seq_len=1).validate()

    with pytest.raises(ValueError, match="env.runtime"):
        TrainConfig(env=EnvConfig(runtime="invalid")).validate()  # type: ignore[arg-type]


def test_cli_validate_config_example() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    example_cfg = repo_root / "configs" / "terminal_bench_verl.yaml"
    assert cli_main(["validate-config", str(example_cfg)]) == 0


def test_verl_and_trl_config_compat_roundtrip(tmp_path: Path) -> None:
    verl_yaml = tmp_path / "verl_grpo.yaml"
    verl_yaml.write_text(
        """
data:
  train_batch_size: 4
  max_prompt_length: 2048
  max_response_length: 512
actor_rollout_ref:
  model:
    path: openbmb/MiniCPM5-15B-A2.5B
    enable_gradient_checkpointing: true
  rollout:
    n: 8
    response_length: 512
    temperature: 0.7
    top_p: 0.9
    dtype: bfloat16
    multi_turn:
      enable: true
      max_assistant_turns: 10
      max_concurrent_envs: 6
  actor:
    clip_ratio_low: 0.2
    clip_ratio_high: 0.28
    loss_agg_mode: token-mean
    grad_clip: 0.5
    optim:
      lr: 1.0e-6
algorithm:
  adv_estimator: grpo
  mask_truncated: true
trainer:
  total_training_steps: 20
  save_freq: 5
metalrl:
  state_bits: 8
  max_batch_size: 4
  prefill_chunk_size: 1024
""",
        encoding="utf-8",
    )
    cfg = TrainConfig.from_file(verl_yaml)
    assert cfg.model_path == "openbmb/MiniCPM5-15B-A2.5B"
    assert cfg.prompts_per_step == 4
    assert cfg.rollout.group_size == 8
    assert cfg.rollout.max_new_tokens == 512
    assert cfg.rollout.max_total_tokens == 2560
    assert cfg.rollout.max_turns == 10
    assert cfg.rollout.max_concurrent_envs == 6
    assert cfg.rollout.max_batch_size == 4
    assert cfg.rollout.prefill_chunk_size == 1024
    assert cfg.rollout.mask_truncated is True
    assert cfg.loss_type == "dapo"
    assert cfg.loss_reduction == "token"
    assert cfg.num_steps == 20
    assert cfg.checkpoint_every == 5
    assert cfg.optimizer.grad_clip_norm == 0.5

    # Export back to veRL dict and re-parse cleanly
    reloaded = TrainConfig.from_dict(cfg.to_verl_dict())
    assert reloaded.model_path == cfg.model_path
    assert reloaded.rollout.group_size == cfg.rollout.group_size
    assert reloaded.rollout.max_turns == cfg.rollout.max_turns

    # TRL GRPOConfig compatibility
    trl_dict = {
        "model_name_or_path": "openbmb/MiniCPM5-15B-A2.5B",
        "num_generations": 6,
        "max_prompt_length": 1024,
        "max_completion_length": 512,
        "loss_type": "dr_grpo",
        "beta": 0.01,
        "epsilon": 0.2,
        "epsilon_high": 0.28,
        "temperature": 0.9,
        "top_p": 0.95,
        "learning_rate": 2e-6,
        "per_device_train_batch_size": 3,
        "max_steps": 15,
        "mask_truncated_completions": True,
    }
    trl_cfg = TrainConfig.from_dict(trl_dict)
    assert trl_cfg.model_path == "openbmb/MiniCPM5-15B-A2.5B"
    assert trl_cfg.rollout.group_size == 6
    assert trl_cfg.rollout.max_new_tokens == 512
    assert trl_cfg.rollout.max_total_tokens == 1536
    assert trl_cfg.loss_type == "dr_grpo"
    assert trl_cfg.kl_beta == 0.01
    assert trl_cfg.prompts_per_step == 3
    assert trl_cfg.num_steps == 15
    assert trl_cfg.rollout.mask_truncated is True
    assert trl_cfg.to_trl_dict()["num_generations"] == 6


def test_chunked_rlvr_head_backward_exact_match_with_loss_mask() -> None:
    mx.random.seed(123)
    seq_len, dim, vocab = 12, 16, 40
    hidden = mx.random.normal((seq_len, dim)).astype(mx.float32)
    weight = mx.random.normal((vocab, dim)).astype(mx.float32)
    targets = mx.array([1, 5, 9, 2, 11, 3, 7, 15, 0, 4, 8, 6], dtype=mx.int32)
    old_lps = mx.random.normal((seq_len,)).astype(mx.float32) - 3.5
    # Chunk size 4 -> chunk 0 mixed [1,1,0,0], chunk 1 ALL ZERO [0,0,0,0] (skipped!),
    # chunk 2 mixed [1,0,1,1].
    loss_mask = mx.array([1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1], dtype=mx.float32)
    adv_val = 0.75
    loss_scale = 0.4

    c_loss, c_gh, c_gw, c_metrics = chunked_rlvr_head_backward(
        hidden,
        weight,
        targets,
        old_lps,
        adv_val,
        loss_mask=loss_mask,
        chunk_size=4,
        promote_head_f32=True,
        loss_scale=loss_scale,
        compute_weight_grad=True,
    )
    assert c_gw is not None

    def _ref_loss(h: mx.array, w: mx.array) -> mx.array:
        logits = h @ w.T
        lps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        picked = mx.take_along_axis(lps, targets[:, None], axis=-1).squeeze(-1)
        adv = mx.full((seq_len,), adv_val, dtype=mx.float32)
        loss, _ = rlvr_policy_loss_with_metrics(picked, old_lps, adv, loss_mask)
        return loss * loss_scale

    ref_loss, (ref_gh, ref_gw) = mx.value_and_grad(_ref_loss, argnums=(0, 1))(hidden, weight)

    logits_full = hidden @ weight.T
    lps_full = logits_full - mx.logsumexp(logits_full, axis=-1, keepdims=True)
    picked_full = mx.take_along_axis(lps_full, targets[:, None], axis=-1).squeeze(-1)
    _, ref_metrics = rlvr_policy_loss_with_metrics(
        picked_full, old_lps, mx.full((seq_len,), adv_val), loss_mask
    )
    mx.eval(ref_loss, ref_gh, ref_gw, c_gh, c_gw, *ref_metrics.values())

    assert abs(c_loss - float(ref_loss.item())) < 1e-5
    assert mx.allclose(c_gh, ref_gh, atol=1e-5).item()
    assert mx.allclose(c_gw, ref_gw, atol=1e-5).item()
    # Masked positions (env observation tokens) must have exact zero gradient.
    assert mx.max(mx.abs(c_gh[2:8])).item() == 0.0
    assert abs(c_metrics["ratio_mean"] - float(ref_metrics["ratio_mean"].item())) < 1e-5
    assert c_metrics["approx_kl"] == pytest.approx(
        float(ref_metrics["approx_kl"].item()), rel=1e-5, abs=1e-5
    )


def test_chunked_rlvr_head_backward_all_zero_mask_returns_zeros() -> None:
    hidden = mx.ones((6, 8), dtype=mx.float32)
    weight = mx.ones((16, 8), dtype=mx.float32)
    targets = mx.zeros((6,), dtype=mx.int32)
    old_lps = mx.zeros((6,), dtype=mx.float32)
    zero_mask = mx.zeros((6,), dtype=mx.float32)

    loss, gh, gw, metrics = chunked_rlvr_head_backward(
        hidden, weight, targets, old_lps, 1.0, loss_mask=zero_mask, chunk_size=2
    )
    assert loss == 0.0
    assert gw is not None
    mx.eval(gh, gw)
    assert mx.max(mx.abs(gh)).item() == 0.0
    assert mx.max(mx.abs(gw)).item() == 0.0
    assert metrics["approx_kl"] == 0.0


def test_slice_trajectory_for_training() -> None:
    traj = Trajectory(
        prompt_id="p1",
        prompt_tokens=[1, 2, 3, 4],
        completion_tokens=[10, 11, 12, 13, 14, 15],
        completion_text="abcdef",
        old_logprobs=[-0.1, -0.2, 0.0, 0.0, -0.3, -0.4],
        loss_mask=[1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
    )
    comp, lps, mask, trainable = slice_trajectory_for_training(traj, max_train_seq_len=9)
    assert comp == [10, 11, 12, 13, 14]
    assert lps == [-0.1, -0.2, 0.0, 0.0, -0.3]
    assert mask == [1.0, 1.0, 0.0, 0.0, 1.0]
    assert trainable == 3
