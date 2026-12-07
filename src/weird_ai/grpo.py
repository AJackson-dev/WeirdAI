"""
Mini-GRPO utilities for Weird AI.

This advanced lesson adds the missing reinforcement learning step to the course.
It is educational, not production GRPO. It omits KL penalties, clipped ratios,
reference models, checkpointing, and distributed rollout collection.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Protocol
import torch

GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]

class PolicyModelLike(Protocol):
    def parameters(self): ...

@dataclass
class Rollout:
    prompt: str
    text: str
    evaluation: dict
    reward: float
    advantage: float
    logprob: float
    index: int

@dataclass
class MiniGRPOResult:
    prompt: str
    rollouts: list[Rollout]
    loss: float
    reward_average: float
    advantage_average: float
    optimizer_step_completed: bool
    metadata: dict[str, Any] = field(default_factory=dict)

def extract_reward(evaluation: dict, score_key: str = "overall_score") -> float:
    """Extract a reward from an evaluation dictionary. Missing/invalid rewards become 0.0."""
    # TODO: read score_key, convert to float, return 0.0 on failure.
    try:
        return float(evaluation[score_key])
    except (KeyError, TypeError, ValueError):
        return 0.0

def compute_group_advantages(rewards: Iterable[float], *, normalize: bool=False, epsilon: float=1e-8) -> list[float]:
    """Compute group-relative advantages: reward - mean(rewards)."""
    # TODO: handle empty input, subtract group mean, optionally divide by population std + epsilon.
    rewards = [float(r) for r in rewards]
    if not rewards:
        return []
    group_mean = sum(rewards) / len(rewards)
    advantages = [r - group_mean for r in rewards]
    if normalize:
        variance = sum((r - group_mean) ** 2 for r in rewards) / len(rewards)
        group_std = variance ** 0.5
        advantages = [a / (group_std + epsilon) for a in advantages]
    return advantages

def generate_rollouts(prompt: str, generation_func: GenerationFunction, *, num_rollouts: int=4,
                      temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                      **kwargs: Any) -> list[str]:
    """Generate multiple rollouts from the same prompt."""
    # TODO: validate num_rollouts >= 1, call generation_func repeatedly, forward sampling args.
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be at least 1.")
    return [
        generation_func(prompt, temperature=temperature, top_p=top_p,
                        max_new_tokens=max_new_tokens, **kwargs)
        for _ in range(num_rollouts)
    ]

def evaluate_rollouts(texts: list[str], evaluation_func: EvaluationFunction, *, score_key: str="overall_score") -> tuple[list[dict], list[float]]:
    """Evaluate rollout texts and extract rewards."""
    # TODO: evaluate each text and extract rewards.
    evaluations = [evaluation_func(text) for text in texts]
    rewards = [extract_reward(ev, score_key) for ev in evaluations]
    return evaluations, rewards

def sequence_logprob_from_token_logprobs(token_logprobs: torch.Tensor, *, reduction: str="mean") -> torch.Tensor:
    """Convert token log probabilities into a scalar sequence log probability."""
    # TODO: support reduction='sum' and reduction='mean'; reject others.
    if reduction == "sum":
        return token_logprobs.sum()
    if reduction == "mean":
        return token_logprobs.mean()
    raise ValueError(f"Unsupported reduction: {reduction!r}. Use 'sum' or 'mean'.")

def selected_token_logprobs(logits: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
    """Compute log probabilities of selected target tokens."""
    # TODO: validate shapes, log_softmax logits, gather selected token logprobs.
    if logits.dim() != 2:
        raise ValueError("logits must have shape [sequence_length, vocab_size].")
    if target_token_ids.dim() != 1:
        raise ValueError("target_token_ids must have shape [sequence_length].")
    if logits.size(0) != target_token_ids.size(0):
        raise ValueError("logits and target_token_ids must have the same sequence length.")
    log_probs = torch.log_softmax(logits, dim=-1)
    targets = target_token_ids.to(device=logits.device, dtype=torch.long).unsqueeze(-1)
    return log_probs.gather(dim=-1, index=targets).squeeze(-1)

def compute_policy_gradient_loss(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Compute educational policy-gradient loss: -(advantages * logprobs).mean()."""
    # TODO: validate matching shapes, move advantages to logprobs dtype/device, compute loss.
    if logprobs.shape != advantages.shape:
        raise ValueError(f"Shape mismatch: logprobs {tuple(logprobs.shape)} vs advantages {tuple(advantages.shape)}.")
    advantages = advantages.to(dtype=logprobs.dtype, device=logprobs.device)
    return -(advantages * logprobs).mean()

def compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute average entropy from logits."""
    # TODO: probs=softmax, log_probs=log_softmax, entropy=-(probs*log_probs).sum(dim=-1).mean().
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1).mean()

def build_rollout_records(prompt: str, texts: list[str], evaluations: list[dict], rewards: list[float], advantages: list[float], logprobs: list[float]) -> list[Rollout]:
    """Package rollout information into Rollout dataclasses."""
    # TODO: validate list lengths, build Rollout objects indexed from 1.
    lengths = {len(texts), len(evaluations), len(rewards), len(advantages), len(logprobs)}
    if len(lengths) != 1:
        raise ValueError("texts, evaluations, rewards, advantages, and logprobs must all have the same length.")
    return [
        Rollout(prompt=prompt, text=text, evaluation=ev, reward=float(reward),
                advantage=float(adv), logprob=float(lp), index=i)
        for i, (text, ev, reward, adv, lp) in enumerate(
            zip(texts, evaluations, rewards, advantages, logprobs), start=1)
    ]

def mini_grpo_update(*, prompt: str, model: PolicyModelLike, optimizer: torch.optim.Optimizer,
                     generation_func: GenerationFunction, evaluation_func: EvaluationFunction,
                     logprob_func: Callable[[str, str], torch.Tensor], num_rollouts: int=4,
                     score_key: str="overall_score", normalize_advantages: bool=False,
                     temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                     gradient_clip_norm: Optional[float]=None, **kwargs: Any) -> MiniGRPOResult:
    """Run one educational mini-GRPO update."""
    # TODO: generate, evaluate, compute advantages, compute differentiable logprobs, compute loss,
    # zero_grad/backward/optional clip/optimizer.step, return MiniGRPOResult.
    texts = generate_rollouts(prompt, generation_func, num_rollouts=num_rollouts,
                              temperature=temperature, top_p=top_p,
                              max_new_tokens=max_new_tokens, **kwargs)

    # 2. Score each rollout.
    evaluations, rewards = evaluate_rollouts(texts, evaluation_func, score_key=score_key)

    # 3. Compare each rollout with its group.
    advantages = compute_group_advantages(rewards, normalize=normalize_advantages)

    # 4. Differentiable log probabilities (keep them as tensors!).
    logprob_tensors = [logprob_func(prompt, text).reshape(()) for text in texts]
    logprobs = torch.stack(logprob_tensors)
    advantage_tensor = torch.tensor(advantages, dtype=logprobs.dtype, device=logprobs.device)

    # 5. Policy-gradient loss.
    loss = compute_policy_gradient_loss(logprobs, advantage_tensor)

    # 6. Update the model.
    optimizer.zero_grad()
    loss.backward()
    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    optimizer.step()

    # 7. Package results for inspection.
    rollouts = build_rollout_records(prompt, texts, evaluations, rewards, advantages,
                                     [lp.item() for lp in logprobs.detach()])
    return MiniGRPOResult(
        prompt=prompt,
        rollouts=rollouts,
        loss=loss.item(),
        reward_average=sum(rewards) / len(rewards),
        advantage_average=sum(advantages) / len(advantages),
        optimizer_step_completed=True,
        metadata={
            "num_rollouts": num_rollouts,
            "normalize_advantages": normalize_advantages,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "gradient_clip_norm": gradient_clip_norm,
        },
    )

def summarize_mini_grpo_result(result: MiniGRPOResult) -> str:
    """Create a readable summary of one mini-GRPO update."""
    # TODO: include prompt, loss, avg reward/advantage, rollout details, optimizer status.
    lines = [
        "Mini-GRPO Update Summary",
        f"Prompt: {result.prompt}",
        f"Loss: {result.loss:.4f}",
        f"Average reward: {result.reward_average:.4f}",
        f"Average advantage: {result.advantage_average:.4f}",
        f"Rollouts: {len(result.rollouts)}",
    ]
    for r in result.rollouts:
        preview = r.text.replace("\n", " ")
        if len(preview) > 60:
            preview = preview[:57] + "..."
        lines.append(
            f"  #{r.index}: reward={r.reward:.3f} advantage={r.advantage:+.3f} "
            f"logprob={r.logprob:.3f} | {preview}"
        )
    status = "completed" if result.optimizer_step_completed else "not completed"
    lines.append(f"Optimizer step: {status}")
    return "\n".join(lines)
