# probes/copy_target.py

import math
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from .base import ProbeBase
from .registry import register_probe
from model.hooks import QKVOActivationCache, setup_qkvo_hooks


def _get_inner_model(model):
    """
    DDP 包装时返回 model.module，否则返回 model 本身。
    """
    return model.module if hasattr(model, "module") else model


def _get_device(model):
    """
    获取当前模型参数所在 device。
    """
    return next(model.parameters()).device


def _dist_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank_world_size() -> tuple[int, int]:
    if _dist_is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _find_match_pos(
    tokens: torch.Tensor,
    t: int,
    induction_match: str,
    match_choice: str,
) -> int:
    """
    返回历史匹配位置 p。

    induction_match:
        - "current":  key = tokens[t]，在 tokens[:t] 中找历史匹配
        - "previous": key = tokens[t - 1]，在 tokens[:t - 1] 中找历史匹配

    match_choice:
        - "last": 取最近一次历史匹配
        - "first": 取第一次历史匹配

    返回:
        p: 历史匹配位置
        -1: 没找到
    """
    if induction_match == "previous":
        if t == 0:
            return -1
        key = int(tokens[t - 1].item())
        left = tokens[:t - 1]

    elif induction_match == "current":
        key = int(tokens[t].item())
        left = tokens[:t]

    else:
        raise ValueError(f"Unknown induction_match: {induction_match}")

    pos = (left == key).nonzero(as_tuple=True)[0]
    if pos.numel() == 0:
        return -1

    if match_choice == "last":
        return int(pos[-1].item())
    elif match_choice == "first":
        return int(pos[0].item())
    else:
        raise ValueError(f"Unknown match_choice: {match_choice}")


def _make_induction_sequences(
    num_samples: int,
    seq_len: int,
    vocab_size: int,
    device,
    cycle_len: int = 16,
    avoid_ids: set | None = None,
) -> torch.Tensor:
    """
    生成标准 synthetic induction 序列：

        [block, block, block, ...]

    返回:
        tokens_full: [num_samples, seq_len + 1]
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if cycle_len <= 0:
        raise ValueError(f"cycle_len must be positive, got {cycle_len}")

    avoid_ids = set(avoid_ids or set())

    block = torch.randint(
        low=0,
        high=vocab_size,
        size=(num_samples, cycle_len),
        device=device,
        dtype=torch.long,
    )

    if avoid_ids:
        # 找第一个不在 avoid_ids 里的 candidate 作为统一替换值，
        # 避免多个连续特殊 id 时逐个替换留下漏网之鱼的问题。
        allowed_replacement = None
        for candidate in range(vocab_size):
            if candidate not in avoid_ids:
                allowed_replacement = candidate
                break

        if allowed_replacement is None:
            raise ValueError("No valid token id available after excluding avoid_ids.")

        replacement = torch.tensor(
            allowed_replacement,
            device=device,
            dtype=torch.long,
        )

        avoid_mask = torch.zeros_like(block, dtype=torch.bool)
        for avoid_id in avoid_ids:
            avoid_mask |= (block == int(avoid_id))

        block = torch.where(avoid_mask, replacement, block)

    target_len = seq_len + 1
    repeats = math.ceil(target_len / cycle_len)
    tokens_full = block.repeat(1, repeats)[:, :target_len]

    return tokens_full


def _compute_induction_objective_from_z(
    model,
    tokens_full: torch.Tensor,
    layer: int,
    head: int,
    seq_len: int,
    induction_match: str,
    match_choice: str,
    device,
    cache: QKVOActivationCache,
    start_t: int = 0,
) -> torch.Tensor:
    """
    标准 induction probe objective：

        f = sum_t result_head[t] · W_U[:, tokens[p + 1]]

    其中：
        result_head[t] = z_head[t] @ W_O[head]

    注意：
        - 此函数只支持 batch_size=1。
        - hook 的注册和清理由外层 compute_grad 负责；
          此函数只负责 cache.clear()，不注册/移除 hook。
    """
    inner = _get_inner_model(model)
    attn = inner.blocks[layer].attn

    tokens_full = tokens_full.to(device)

    if tokens_full.ndim != 2:
        raise ValueError(
            f"tokens_full must be rank-2 [batch, seq], got shape {tuple(tokens_full.shape)}"
        )

    if tokens_full.shape[0] != 1:
        raise ValueError(
            "Standard induction probe currently expects batch_size=1. "
            f"Got batch_size={tokens_full.shape[0]}."
        )

    if tokens_full.shape[1] < seq_len + 1:
        raise ValueError(
            f"tokens_full length must be at least seq_len + 1 = {seq_len + 1}, "
            f"got {tokens_full.shape[1]}."
        )

    input_ids = tokens_full[:, :seq_len]

    cache.clear()

    with torch.enable_grad():
        _ = model(input_ids)

    if cache.Z is None:
        raise RuntimeError(
            "hook_z missing; cannot compute standard induction probe. "
            "Please check setup_qkvo_hooks and TransformerLens hook names."
        )

    # cache.Z: [1, S, n_heads, d_head]
    z_head = cache.Z[:, :, head, :].float()

    # W_O[head]: [d_head, d_model]
    W_O_head = attn.W_O[head].float()

    # result_head: [1, S, d_model]
    result_head = z_head @ W_O_head

    W_U = inner.W_U.float()
    seq = tokens_full[0]
    S = input_ids.shape[1]

    contribs = []

    for t in range(start_t, S):
        p = _find_match_pos(
            tokens=seq,
            t=t,
            induction_match=induction_match,
            match_choice=match_choice,
        )

        if p < 0:
            continue

        if p + 1 >= seq.shape[0]:
            continue

        target_token = int(seq[p + 1].item())
        u_col = W_U[:, target_token]

        contrib = torch.dot(result_head[0, t], u_col)
        contribs.append(contrib)

    if len(contribs) == 0:
        return torch.tensor(
            0.0,
            device=device,
            dtype=torch.float32,
            requires_grad=True,
        )

    return torch.stack(contribs).sum()


def _get_avoid_token_ids(inner) -> set:
    """
    从 tokenizer 中取 pad/eos，避免 synthetic block 里采到这些特殊 token。
    """
    avoid = set()

    tokenizer = getattr(inner, "tokenizer", None)
    if tokenizer is None:
        return avoid

    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)

    if pad_token_id is not None:
        avoid.add(int(pad_token_id))
    if eos_token_id is not None:
        avoid.add(int(eos_token_id))

    return avoid


def _get_seq_len(cfg: dict) -> int:
    """
    优先从 data.seq_length 取。
    如果没有，则从 probe.seq_len 取。
    """
    if "data" in cfg and "seq_length" in cfg["data"]:
        return int(cfg["data"]["seq_length"])
    if "probe" in cfg and "seq_len" in cfg["probe"]:
        return int(cfg["probe"]["seq_len"])
    raise KeyError("seq_length not found. Please set data.seq_length or probe.seq_len.")


def _get_probe_num_samples(cfg: dict) -> int:
    """
    兼容 num_samples 和 num_seqs 两种写法。
    """
    pcfg = cfg["probe"]

    if "num_samples" in pcfg:
        return int(pcfg["num_samples"])
    if "num_seqs" in pcfg:
        return int(pcfg["num_seqs"])

    raise KeyError("Please set probe.num_samples or probe.num_seqs.")


def _all_reduce_accumulators_and_count(
    accs: list[torch.Tensor],
    local_count: int,
    device,
) -> tuple[list[torch.Tensor], float]:
    """
    对 probe 梯度 accumulator 和样本计数做分布式聚合。

    返回:
        global_accs
        global_count
    """
    count = torch.tensor(
        [float(local_count)],
        device=device,
        dtype=torch.float32,
    )

    if _dist_is_initialized():
        for acc in accs:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)

    global_count = float(count.item())
    if global_count <= 0:
        raise RuntimeError("No probe samples were processed.")

    return accs, global_count


def _remove_hooks(inner, hooks: list) -> None:
    """
    与参考文件保持一致的 hook 清理逻辑：
    先尝试 reset_hooks(hooks)，失败则 fallback 到 remove_all_hook_fns()。
    """
    try:
        inner.reset_hooks(hooks)
    except Exception:
        try:
            inner.remove_all_hook_fns()
        except Exception:
            pass


@register_probe("copy_target_synthetic")
class CopyTargetSyntheticProbe(ProbeBase):
    def build_dataloader(self, cfg: dict) -> None:
        return None

    def compute_grad(self, model, cfg: dict, mode: str) -> tuple:
        pcfg = cfg["probe"]

        layer = int(cfg["target"]["layer"])
        head = int(cfg["target"]["head"])

        seq_len = _get_seq_len(cfg)
        total_num_samples = _get_probe_num_samples(cfg)

        induction_match = pcfg.get("induction_match", "current")
        match_choice = pcfg.get("match_choice", "last")
        cycle_len = int(pcfg.get("cycle_len", 16))

        rank, world_size = _get_rank_world_size()
        local_num_samples = math.ceil(total_num_samples / world_size)

        device = _get_device(model)
        inner = _get_inner_model(model)
        attn = inner.blocks[layer].attn

        avoid_ids = _get_avoid_token_ids(inner)

        tokens_all = _make_induction_sequences(
            num_samples=local_num_samples,
            seq_len=seq_len,
            vocab_size=int(inner.cfg.d_vocab),
            device=device,
            cycle_len=cycle_len,
            avoid_ids=avoid_ids,
        )

        cache = QKVOActivationCache()
        hooks = setup_qkvo_hooks(inner, layer, cache, verbose=False)

        try:
            if mode == "qk":
                v_acc_qk = torch.zeros(
                    int(inner.cfg.d_model),
                    2 * int(inner.cfg.d_head),
                    device=device,
                    dtype=torch.float32,
                )

                for i in range(local_num_samples):
                    tokens_full = tokens_all[i:i + 1]

                    with torch.enable_grad():
                        objective = _compute_induction_objective_from_z(
                            model=model,
                            tokens_full=tokens_full,
                            layer=layer,
                            head=head,
                            seq_len=seq_len,
                            induction_match=induction_match,
                            match_choice=match_choice,
                            device=device,
                            cache=cache,
                            start_t=cycle_len,
                        )

                        grads = torch.autograd.grad(
                            outputs=objective,
                            inputs=[attn.W_Q, attn.W_K],
                            retain_graph=False,
                            create_graph=False,
                            allow_unused=False,
                        )

                    gq = grads[0][head].float()
                    gk = grads[1][head].float()
                    v_acc_qk.add_(torch.cat([gq, gk], dim=-1))
                    cache.clear()

                [v_acc_qk], global_count = _all_reduce_accumulators_and_count(
                    accs=[v_acc_qk],
                    local_count=local_num_samples,
                    device=device,
                )

                return (v_acc_qk / global_count,)

            if mode == "qkvo":
                v_acc_qk = torch.zeros(
                    int(inner.cfg.d_model),
                    2 * int(inner.cfg.d_head),
                    device=device,
                    dtype=torch.float32,
                )

                v_acc_v = torch.zeros(
                    int(inner.cfg.d_model),
                    int(inner.cfg.d_head),
                    device=device,
                    dtype=torch.float32,
                )

                v_acc_o = torch.zeros(
                    int(inner.cfg.d_head),
                    int(inner.cfg.d_model),
                    device=device,
                    dtype=torch.float32,
                )

                for i in range(local_num_samples):
                    tokens_full = tokens_all[i:i + 1]

                    with torch.enable_grad():
                        objective = _compute_induction_objective_from_z(
                            model=model,
                            tokens_full=tokens_full,
                            layer=layer,
                            head=head,
                            seq_len=seq_len,
                            induction_match=induction_match,
                            match_choice=match_choice,
                            device=device,
                            cache=cache,
                            start_t=cycle_len,
                        )

                        grads = torch.autograd.grad(
                            outputs=objective,
                            inputs=[attn.W_Q, attn.W_K, attn.W_V, attn.W_O],
                            retain_graph=False,
                            create_graph=False,
                            allow_unused=False,
                        )

                    gq = grads[0][head].float()
                    gk = grads[1][head].float()
                    gv = grads[2][head].float()
                    go = grads[3][head].float()

                    v_acc_qk.add_(torch.cat([gq, gk], dim=-1))
                    v_acc_v.add_(gv)
                    v_acc_o.add_(go)
                    cache.clear()

                [v_acc_qk, v_acc_v, v_acc_o], global_count = _all_reduce_accumulators_and_count(
                    accs=[v_acc_qk, v_acc_v, v_acc_o],
                    local_count=local_num_samples,
                    device=device,
                )

                return (
                    v_acc_qk / global_count,
                    v_acc_v / global_count,
                    v_acc_o / global_count,
                )

            raise ValueError(f"Unsupported mode for copy_target_synthetic: {mode}")

        finally:
            _remove_hooks(inner, hooks)
            cache.clear()


@register_probe("copy_target_dataset")
class CopyTargetDatasetProbe(ProbeBase):
    def build_dataloader(self, cfg: dict) -> DataLoader:
        from data.loader import build_dataloaders

        rank, world_size = _get_rank_world_size()
        seq_len = _get_seq_len(cfg)

        _, dl_influence = build_dataloaders(
            npy_path=cfg["data"]["npy_path"],
            num_train_samples=int(cfg["data"]["num_train_samples"]),
            batch_size_ekfac=int(cfg["data"]["batch_size_ekfac"]),
            batch_size_influence=1,
            rank=rank,
            world_size=world_size,
            num_workers=int(cfg["data"].get("num_workers", 2)),
            seq_length=seq_len,
        )

        return dl_influence

    def compute_grad(self, model, cfg: dict, mode: str) -> tuple:
        pcfg = cfg["probe"]

        layer = int(cfg["target"]["layer"])
        head = int(cfg["target"]["head"])

        seq_len = _get_seq_len(cfg)

        induction_match = pcfg.get("induction_match", "current")
        match_choice = pcfg.get("match_choice", "last")
        start_t = int(pcfg.get("start_t", 0))

        device = _get_device(model)
        inner = _get_inner_model(model)
        attn = inner.blocks[layer].attn

        # 从 build_dataloader 获取真实数据集的 dataloader
        dl = self.build_dataloader(cfg)

        cache = QKVOActivationCache()
        hooks = setup_qkvo_hooks(inner, layer, cache, verbose=False)

        try:
            if mode == "qk":
                v_acc_qk = torch.zeros(
                    int(inner.cfg.d_model),
                    2 * int(inner.cfg.d_head),
                    device=device,
                    dtype=torch.float32,
                )
                local_count = 0

                for batch_tokens, _batch_indices in dl:
                    tokens_full = batch_tokens.to(device)

                    if tokens_full.shape[0] != 1:
                        raise ValueError(
                            "copy_target_dataset probe expects batch_size_influence=1."
                        )

                    with torch.enable_grad():
                        objective = _compute_induction_objective_from_z(
                            model=model,
                            tokens_full=tokens_full,
                            layer=layer,
                            head=head,
                            seq_len=seq_len,
                            induction_match=induction_match,
                            match_choice=match_choice,
                            device=device,
                            cache=cache,
                            start_t=start_t,
                        )

                        grads = torch.autograd.grad(
                            outputs=objective,
                            inputs=[attn.W_Q, attn.W_K],
                            retain_graph=False,
                            create_graph=False,
                            allow_unused=False,
                        )

                    gq = grads[0][head].float()
                    gk = grads[1][head].float()
                    v_acc_qk.add_(torch.cat([gq, gk], dim=-1))
                    local_count += 1
                    cache.clear()

                [v_acc_qk], global_count = _all_reduce_accumulators_and_count(
                    accs=[v_acc_qk],
                    local_count=local_count,
                    device=device,
                )

                return (v_acc_qk / global_count,)

            if mode == "qkvo":
                v_acc_qk = torch.zeros(
                    int(inner.cfg.d_model),
                    2 * int(inner.cfg.d_head),
                    device=device,
                    dtype=torch.float32,
                )

                v_acc_v = torch.zeros(
                    int(inner.cfg.d_model),
                    int(inner.cfg.d_head),
                    device=device,
                    dtype=torch.float32,
                )

                v_acc_o = torch.zeros(
                    int(inner.cfg.d_head),
                    int(inner.cfg.d_model),
                    device=device,
                    dtype=torch.float32,
                )
                local_count = 0

                for batch_tokens, _batch_indices in dl:
                    tokens_full = batch_tokens.to(device)

                    if tokens_full.shape[0] != 1:
                        raise ValueError(
                            "copy_target_dataset probe expects batch_size_influence=1."
                        )

                    with torch.enable_grad():
                        objective = _compute_induction_objective_from_z(
                            model=model,
                            tokens_full=tokens_full,
                            layer=layer,
                            head=head,
                            seq_len=seq_len,
                            induction_match=induction_match,
                            match_choice=match_choice,
                            device=device,
                            cache=cache,
                            start_t=start_t,
                        )

                        grads = torch.autograd.grad(
                            outputs=objective,
                            inputs=[attn.W_Q, attn.W_K, attn.W_V, attn.W_O],
                            retain_graph=False,
                            create_graph=False,
                            allow_unused=False,
                        )

                    gq = grads[0][head].float()
                    gk = grads[1][head].float()
                    gv = grads[2][head].float()
                    go = grads[3][head].float()

                    v_acc_qk.add_(torch.cat([gq, gk], dim=-1))
                    v_acc_v.add_(gv)
                    v_acc_o.add_(go)
                    local_count += 1
                    cache.clear()

                [v_acc_qk, v_acc_v, v_acc_o], global_count = _all_reduce_accumulators_and_count(
                    accs=[v_acc_qk, v_acc_v, v_acc_o],
                    local_count=local_count,
                    device=device,
                )

                return (
                    v_acc_qk / global_count,
                    v_acc_v / global_count,
                    v_acc_o / global_count,
                )

            raise ValueError(f"Unsupported mode for copy_target_dataset: {mode}")

        finally:
            _remove_hooks(inner, hooks)
            cache.clear()



