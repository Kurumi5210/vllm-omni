# MiniMax-H3 DiT 通信与计算重叠（vllm-omni 0.32.0，官方镜像 vllm/vllm-omni@sha256:f713b909…）。
# 用法（容器里）：python3 h3_overlap.py --install      把本文件装进 vllm-omni，可重复执行
#               H3_OVERLAP=4,4 vllm-omni serve ...      起服务时打开；不设或设成 0 就是原版
# H3_OVERLAP=<token 块数>,<attention 组数>：
#   token 块数    attention 之后的部分（输出投影 → TP 归约 → AdaLN 归一化 → MLP → TP 归约 → 门控）按 token 切成几块流水，
#                 TP all-reduce 在独立的高优先级 CUDA 流上做，和下一块的矩阵乘同时跑。
#   attention 组数 只在开了 Ulysses（--usp > 1）时生效：attention 按头分组，组间的 all-to-all 和别组的 attention 同时跑。
# 两种切分都不改变任何算子的计算，输出与原版逐位一致（减层模型 TP2×U2 实测 256 个 block、40 余条成片哈希全部相同）。
import dataclasses
import functools
import os
import shutil
import sys
from pathlib import Path

PACKAGE_DIR = 'vllm_omni/diffusion/models/minimax_h3'
HOOK = '\n# --- h3_overlap hook ---\nfrom .h3_overlap import install as _h3_overlap_install\n_h3_overlap_install(MiniMaxH3DiTBlock)\n'


def _config():
    text = os.environ.get('H3_OVERLAP', '').strip()
    if text in ('', '0', 'off'):
        return None
    parts = [int(x) for x in text.split(',')]
    chunks = parts[0]
    groups = parts[1] if len(parts) > 1 else 1
    if chunks < 1 or groups < 1:
        raise ValueError(f'H3_OVERLAP={text!r}: 块数和组数都要 >= 1')
    return chunks, groups


def install(block_cls):
    """由 vllm-omni 的 minimax_h3_transformer 模块末尾调用（每个 worker 进程各一次）。"""
    cfg = _config()
    if cfg is None or getattr(block_cls, '_h3_overlap', None):
        return
    import torch
    import torch.distributed as dist
    import triton
    from vllm.distributed import get_tp_group
    from vllm.logger import init_logger
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.layers import indexed_modulation as im

    chunks, groups = cfg
    streams = {}
    state = {'attn': False}

    def comm_stream():
        device = torch.cuda.current_device()
        if device not in streams:
            streams[device] = torch.cuda.Stream(priority=-100)  # 自动映射到最高优先级
        return streams[device]

    class Passthrough(torch.nn.Module):
        def forward(self, x):
            return x, None

    passthrough = Passthrough()

    def token_bounds(rows):
        size = -(-rows // chunks)
        size = -(-size // 128) * 128
        return [(s, min(s + size, rows)) for s in range(0, rows, size)]

    def indexed_gate_into(out, x, gate, other, indices):
        rows, hidden = x.shape
        im._launch_row_chunks(
            im._indexed_gate_kernel, rows, x.device.type,
            out, x, gate, other, indices, hidden,
            out.stride(0), x.stride(0), gate.stride(0), other.stride(0), indices.stride(0),
            block_n=triton.next_power_of_2(hidden), num_warps=8,
        )

    original_block_forward = block_cls.forward

    @functools.wraps(original_block_forward)
    def block_forward(self, x, *, t_emb, combined_indices, rope_table, cu_seqlens, max_seqlen, packed_total,
                      num_requests=1, sp_seq_lens=None, video_layout=None, vsa_prefix_segments=(), vdn_window=None):
        attn, mlp = self.attn, self.mlp
        out_proj, fc1, act, fc2 = attn.out_proj, mlp.fc1, mlp.act_fn, mlp.fc2
        if (x.device.type != 'cuda' or attn.vdn is not None or attn.to_gate_compress is not None
                or out_proj.bias is not None or fc2.bias is not None or out_proj.tp_size == 1
                or not out_proj.input_is_parallel or not fc2.input_is_parallel or chunks == 1 and groups == 1):
            return original_block_forward(
                self, x, t_emb=t_emb, combined_indices=combined_indices, rope_table=rope_table,
                cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, packed_total=packed_total, num_requests=num_requests,
                sp_seq_lens=sp_seq_lens, video_layout=video_layout, vsa_prefix_segments=vsa_prefix_segments,
                vdn_window=vdn_window)
        group = get_tp_group().device_group
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        residual = x
        h = im.rms_norm_indexed_scale_shift(x, self.norm1.weight, shift_msa, scale_msa, combined_indices,
                                            self.norm1.variance_epsilon)
        attn._modules['out_proj'] = passthrough
        state['attn'] = True
        try:
            a = attn(h, rope_table=rope_table, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                     packed_total=packed_total, num_requests=num_requests, sp_seq_lens=sp_seq_lens,
                     video_layout=video_layout, vsa_prefix_segments=vsa_prefix_segments, vdn_window=vdn_window)
        finally:
            attn._modules['out_proj'] = out_proj
            state['attn'] = False

        main = torch.cuda.current_stream()
        comm = comm_stream()
        bounds = token_bounds(x.shape[0])
        ys, done1 = [], []
        for start, end in bounds:
            y = out_proj.quant_method.apply(out_proj, a[start:end], None)
            comm.wait_stream(main)
            with torch.cuda.stream(comm):
                dist.all_reduce(y, group=group)
            event = torch.cuda.Event()
            event.record(comm)
            ys.append(y)
            done1.append(event)
        xs, zs, done2 = [], [], []
        for index, (start, end) in enumerate(bounds):
            main.wait_event(done1[index])
            x_part, h_part = im.indexed_gate_rms_norm_scale_shift(
                residual[start:end], gate_msa, ys[index], self.norm2.weight, shift_mlp, scale_mlp,
                combined_indices[start:end], self.norm2.variance_epsilon)
            hidden, _ = fc1(h_part)
            z = fc2.quant_method.apply(fc2, act(hidden), None)
            comm.wait_stream(main)
            with torch.cuda.stream(comm):
                dist.all_reduce(z, group=group)
            event = torch.cuda.Event()
            event.record(comm)
            xs.append(x_part)
            zs.append(z)
            done2.append(event)
        out = torch.empty_like(x)
        for index, (start, end) in enumerate(bounds):
            main.wait_event(done2[index])
            indexed_gate_into(out[start:end], xs[index], gate_mlp, zs[index], combined_indices[start:end])
        return out

    original_forward_impl = Attention._forward_impl

    @functools.wraps(original_forward_impl)
    def forward_impl(self, query, key, value, attn_metadata=None):
        if not state['attn'] or groups <= 1:
            return original_forward_impl(self, query, key, value, attn_metadata)
        strategy = self._get_active_parallel_strategy()
        if (strategy.name != 'ulysses' or self.use_ring or getattr(self, '_explicit_cross_contract', False)
                or self._active_paged_kv_adapter() is not None or query.ndim != 4
                or query.shape[2] != key.shape[2] or attn_metadata is None
                or attn_metadata.joint_query is not None or attn_metadata.attn_mask is not None):
            return original_forward_impl(self, query, key, value, attn_metadata)
        world = strategy._sp_group.ulysses_world_size
        heads = query.shape[2]
        if heads % world:
            return original_forward_impl(self, query, key, value, attn_metadata)
        units = heads // world
        count = min(groups, units)
        cuts = [round(i * units / count) * world for i in range(count + 1)]
        main = torch.cuda.current_stream()
        comm = comm_stream()
        comm.wait_stream(main)
        staged = []
        for h0, h1 in zip(cuts, cuts[1:]):
            meta = dataclasses.replace(attn_metadata, extra=dict(attn_metadata.extra))
            with torch.cuda.stream(comm):
                q, k, v, meta, ctx = strategy.pre_attention(
                    query[:, :, h0:h1], key[:, :, h0:h1], value[:, :, h0:h1], meta)
            event = torch.cuda.Event()
            event.record(comm)
            for tensor in (q, k, v):
                tensor.record_stream(main)
            staged.append((q, k, v, meta, ctx, event))
        outs = []
        for q, k, v, meta, ctx, event in staged:
            main.wait_event(event)
            o = self._run_local_attention(q, k, v, self._with_kv_cache_dtype(meta))
            comm.wait_stream(main)
            o.record_stream(comm)
            with torch.cuda.stream(comm):
                r = strategy.post_attention(o, ctx)
            r.record_stream(main)
            outs.append(r)
        main.wait_stream(comm)
        return torch.cat(outs, dim=2)

    block_cls.forward = block_forward
    block_cls._h3_overlap = cfg
    Attention._forward_impl = forward_impl
    init_logger(__name__).info('h3_overlap: TP 归约按 %d 块流水，Ulysses attention 按 %d 组流水', chunks, groups)


def _install_into_package():
    import vllm_omni
    target_dir = Path(vllm_omni.__file__).parent.parent / PACKAGE_DIR
    model = target_dir / 'minimax_h3_transformer.py'
    shutil.copyfile(__file__, target_dir / 'h3_overlap.py')
    source = model.read_text()
    if HOOK not in source:
        model.write_text(source + HOOK)
        print(f'已安装：{target_dir}/h3_overlap.py，并在 {model.name} 末尾挂上钩子')
    else:
        print(f'已更新 {target_dir}/h3_overlap.py（钩子之前已装过）')


if __name__ == '__main__':
    if sys.argv[1:] != ['--install']:
        sys.exit('用法：python3 h3_overlap.py --install')
    _install_into_package()
