#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# from collections.abc import Iterable
# mypy: ignore-errors

import torch
import torch_npu
from einops import rearrange
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fla.ops import chunk_gated_delta_rule
from vllm.model_executor.layers.fla.ops.l2norm import l2norm_fwd
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.model_executor.models.qwen3_next import Qwen3NextGatedDeltaNet
from vllm.triton_utils import tl, triton
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionMetadata  # type: ignore
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector
from vllm_ascend.ops.triton.fla.fused_qkvzba_split_reshape import fused_qkvzba_split_reshape_cat
from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
from vllm_ascend.utils import enable_sp


@triton.jit
def _make_chunk_metadata_kernel(
    seq_starts_ptr,
    seq_lens_ptr,
    active_seq_indices_ptr,
    active_chunk_lens_ptr,
    chunk_cu_seqlens_ptr,
    chunk_token_counts_ptr,
    chunk_num_active_ptr,
    chunk_token_indices_ptr,
    num_seqs,
    max_chunk_tokens,
    super_chunk_size,
    BLOCK_TOKENS: tl.constexpr,
):
    chunk_idx = tl.program_id(0)
    chunk_base = chunk_idx * super_chunk_size
    active_count = 0
    running_tokens = 0

    active_row_start = chunk_idx * num_seqs
    cu_row_start = chunk_idx * (num_seqs + 1)
    token_row_start = chunk_idx * max_chunk_tokens
    tl.store(chunk_cu_seqlens_ptr + cu_row_start, 0)

    # Each program scans all sequences once and packs the current super-chunk
    # into sequence-major flattened token order.
    for seq_idx in tl.range(0, num_seqs):
        seq_len = tl.load(seq_lens_ptr + seq_idx)
        remaining = seq_len - chunk_base
        chunk_len = tl.where(remaining > 0, remaining, 0)
        chunk_len = tl.minimum(chunk_len, super_chunk_size)
        if chunk_len > 0:
            tl.store(active_seq_indices_ptr + active_row_start + active_count, seq_idx)
            tl.store(active_chunk_lens_ptr + active_row_start + active_count, chunk_len)
            tl.store(
                chunk_cu_seqlens_ptr + cu_row_start + active_count + 1,
                running_tokens + chunk_len,
            )

            seq_start = tl.load(seq_starts_ptr + seq_idx) + chunk_base
            for token_base in tl.range(0, super_chunk_size, BLOCK_TOKENS):
                token_offsets = token_base + tl.arange(0, BLOCK_TOKENS)
                token_mask = token_offsets < chunk_len
                tl.store(
                    chunk_token_indices_ptr
                    + token_row_start
                    + running_tokens
                    + token_offsets,
                    seq_start + token_offsets,
                    mask=token_mask,
                )

            active_count += 1
            running_tokens += chunk_len

    tl.store(chunk_num_active_ptr + chunk_idx, active_count)
    tl.store(chunk_token_counts_ptr + chunk_idx, running_tokens)


@triton.jit
def _make_chunk_payload_kernel(
    chunk_token_indices_ptr,
    chunk_token_counts_ptr,
    query_ptr,
    key_ptr,
    value_ptr,
    g_ptr,
    beta_ptr,
    z_ptr,
    query_packed_ptr,
    key_packed_ptr,
    value_packed_ptr,
    g_packed_ptr,
    beta_packed_ptr,
    z_packed_ptr,
    max_chunk_tokens,
    qk_width,
    vv_width,
    num_v_heads,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_QK_WIDTH: tl.constexpr,
    BLOCK_VV_WIDTH: tl.constexpr,
    BLOCK_G_WIDTH: tl.constexpr,
):
    chunk_idx = tl.program_id(axis=0)
    row_block_idx = tl.program_id(axis=1)
    block_row_start = row_block_idx * BLOCK_ROWS
    token_count = tl.load(chunk_token_counts_ptr + chunk_idx)

    if block_row_start < token_count:
        row_offsets = block_row_start + tl.arange(0, BLOCK_ROWS)
        row_mask = row_offsets < token_count
        src_token_indices = tl.load(
            chunk_token_indices_ptr + chunk_idx * max_chunk_tokens + row_offsets,
            mask=row_mask,
            other=0,
        )
        packed_row_indices = chunk_idx * max_chunk_tokens + row_offsets

        # q/k are viewed as [num_actual_tokens, qk_width] so the kernel can
        # move a wider contiguous block instead of looping over heads.
        for col_base in tl.range(0, qk_width, BLOCK_QK_WIDTH):
            col_offsets = col_base + tl.arange(0, BLOCK_QK_WIDTH)
            qk_mask = row_mask[:, None] & (col_offsets[None, :] < qk_width)
            qk_src_offsets = (
                src_token_indices[:, None] * qk_width + col_offsets[None, :]
            )
            qk_dst_offsets = (
                packed_row_indices[:, None] * qk_width + col_offsets[None, :]
            )
            tl.store(
                query_packed_ptr + qk_dst_offsets,
                tl.load(query_ptr + qk_src_offsets, mask=qk_mask, other=0),
                mask=qk_mask,
            )
            tl.store(
                key_packed_ptr + qk_dst_offsets,
                tl.load(key_ptr + qk_src_offsets, mask=qk_mask, other=0),
                mask=qk_mask,
            )

        # value/z use the same flattened [num_actual_tokens, vv_width] layout.
        for col_base in tl.range(0, vv_width, BLOCK_VV_WIDTH):
            col_offsets = col_base + tl.arange(0, BLOCK_VV_WIDTH)
            vv_mask = row_mask[:, None] & (col_offsets[None, :] < vv_width)
            vv_src_offsets = (
                src_token_indices[:, None] * vv_width + col_offsets[None, :]
            )
            vv_dst_offsets = (
                packed_row_indices[:, None] * vv_width + col_offsets[None, :]
            )
            tl.store(
                value_packed_ptr + vv_dst_offsets,
                tl.load(value_ptr + vv_src_offsets, mask=vv_mask, other=0),
                mask=vv_mask,
            )
            tl.store(
                z_packed_ptr + vv_dst_offsets,
                tl.load(z_ptr + vv_src_offsets, mask=vv_mask, other=0),
                mask=vv_mask,
            )

        for col_base in tl.range(0, num_v_heads, BLOCK_G_WIDTH):
            col_offsets = col_base + tl.arange(0, BLOCK_G_WIDTH)
            gb_mask = row_mask[:, None] & (col_offsets[None, :] < num_v_heads)
            gb_src_offsets = (
                src_token_indices[:, None] * num_v_heads + col_offsets[None, :]
            )
            gb_dst_offsets = (
                packed_row_indices[:, None] * num_v_heads + col_offsets[None, :]
            )
            tl.store(
                g_packed_ptr + gb_dst_offsets,
                tl.load(g_ptr + gb_src_offsets, mask=gb_mask, other=0),
                mask=gb_mask,
            )
            tl.store(
                beta_packed_ptr + gb_dst_offsets,
                tl.load(beta_ptr + gb_src_offsets, mask=gb_mask, other=0),
                mask=gb_mask,
            )


def make_chunk_data(
    seq_starts: torch.Tensor,
    seq_lens: torch.Tensor,
    query_non_spec: torch.Tensor,
    key_non_spec: torch.Tensor,
    value_non_spec: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    z_actual: torch.Tensor,
    super_chunk_size: int,
):
    """
    Build super-chunk descriptors and packed chunk payloads for pure-prefill
    recurrent execution.

    Name:
        make_chunk_data

    Input:
        seq_starts (torch.Tensor):
            shape [num_seqs], dtype torch.int32.
            Flat-token start offset of each sequence, equivalent to
            ``non_spec_query_start_loc[:-1]``.
        seq_lens (torch.Tensor):
            shape [num_seqs], dtype torch.int32.
            Actual length of each sequence, equivalent to
            ``non_spec_query_start_loc[1:] - non_spec_query_start_loc[:-1]``.
        query_non_spec (torch.Tensor):
            shape [1, num_actual_tokens, num_k_heads, head_k_dim].
            Full-token query tensor after convolution and
            ``rearrange_mixed_qkv``.
        key_non_spec (torch.Tensor):
            shape [1, num_actual_tokens, num_k_heads, head_k_dim].
            Full-token key tensor after convolution and
            ``rearrange_mixed_qkv``.
        value_non_spec (torch.Tensor):
            shape [1, num_actual_tokens, num_v_heads, head_v_dim].
            Full-token value tensor after convolution and
            ``rearrange_mixed_qkv``.
        g (torch.Tensor):
            shape [1, num_actual_tokens, num_v_heads].
            Full-token gated-delta gate tensor after
            ``fused_gdn_gating_patch``.
        beta (torch.Tensor):
            shape [1, num_actual_tokens, num_v_heads].
            Full-token gated-delta beta tensor after
            ``fused_gdn_gating_patch``.
        z_actual (torch.Tensor):
            shape [num_actual_tokens, num_v_heads, head_v_dim].
            Full-token output-projection modulation tensor restricted to actual
            prefill tokens.
        super_chunk_size (int):
            Sequence-axis super-chunk size. For each ``chunk_idx``, the helper
            packs tokens in ``[chunk_idx * super_chunk_size,
            (chunk_idx + 1) * super_chunk_size)`` from all active sequences.

    Output:
        chunk_descriptors (list[tuple[int, int, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor]]):
            One descriptor per non-empty super-chunk. Each item is
            ``(chunk_idx, chunk_base, active_seq_indices, active_chunk_lens,
            chunk_cu_seqlens, chunk_token_indices)`` where
            ``active_seq_indices`` has shape [num_active_seqs_i] and dtype
            torch.long, ``active_chunk_lens`` has shape [num_active_seqs_i] and
            dtype torch.int32, ``chunk_cu_seqlens`` has shape
            [num_active_seqs_i + 1] and dtype torch.int32, and
            ``chunk_token_indices`` has shape [chunk_num_tokens_i] and dtype
            torch.long.
        query_chunks (list[torch.Tensor]):
            Item ``i`` has shape [1, chunk_num_tokens_i, num_k_heads,
            head_k_dim].
        key_chunks (list[torch.Tensor]):
            Item ``i`` has shape [1, chunk_num_tokens_i, num_k_heads,
            head_k_dim].
        value_chunks (list[torch.Tensor]):
            Item ``i`` has shape [1, chunk_num_tokens_i, num_v_heads,
            head_v_dim].
        g_chunks (list[torch.Tensor]):
            Item ``i`` has shape [1, chunk_num_tokens_i, num_v_heads].
        beta_chunks (list[torch.Tensor]):
            Item ``i`` has shape [1, chunk_num_tokens_i, num_v_heads].
        z_chunks (list[torch.Tensor]):
            Item ``i`` has shape [chunk_num_tokens_i, num_v_heads, head_v_dim].

    Example:
        chunk_descriptors, query_chunks, key_chunks, value_chunks, g_chunks, \
        beta_chunks, z_chunks = make_chunk_data(
            seq_starts,
            seq_lens,
            query_non_spec,
            key_non_spec,
            value_non_spec,
            g,
            beta,
            z_actual,
            super_chunk_size,
        )
    """
    if super_chunk_size <= 0:
        raise ValueError(f"super_chunk_size must be > 0, got {super_chunk_size}")

    device = seq_starts.device
    tensors = (
        seq_lens,
        query_non_spec,
        key_non_spec,
        value_non_spec,
        g,
        beta,
        z_actual,
    )
    if any(t.device != device for t in tensors):
        raise ValueError("make_chunk_data expects all inputs on the same device")
    if not (
        query_non_spec.shape[0]
        == key_non_spec.shape[0]
        == value_non_spec.shape[0]
        == g.shape[0]
        == beta.shape[0]
        == 1
    ):
        raise ValueError("make_chunk_data expects q/k/v/g/beta batch dim to be 1")

    seq_starts = seq_starts.to(dtype=torch.int32, device=device).contiguous()
    seq_lens = seq_lens.to(dtype=torch.int32, device=device).contiguous()
    query_non_spec = query_non_spec.contiguous()
    key_non_spec = key_non_spec.contiguous()
    value_non_spec = value_non_spec.contiguous()
    g = g.contiguous()
    beta = beta.contiguous()
    z_actual = z_actual.contiguous()

    num_seqs = seq_lens.numel()
    if num_seqs == 0:
        return [], [], [], [], [], [], []

    max_seq_len = int(seq_lens.max().item())
    if max_seq_len == 0:
        return [], [], [], [], [], [], []

    num_super_chunks = triton.cdiv(max_seq_len, super_chunk_size)
    max_chunk_tokens = num_seqs * super_chunk_size
    num_k_heads = query_non_spec.shape[2]
    head_k_dim = query_non_spec.shape[3]
    num_v_heads = value_non_spec.shape[2]
    head_v_dim = value_non_spec.shape[3]
    qk_width = num_k_heads * head_k_dim
    vv_width = num_v_heads * head_v_dim

    active_seq_indices_padded = torch.full(
        (num_super_chunks, num_seqs),
        -1,
        dtype=torch.int32,
        device=device,
    )
    active_chunk_lens_padded = torch.zeros(
        (num_super_chunks, num_seqs),
        dtype=torch.int32,
        device=device,
    )
    chunk_cu_seqlens_padded = torch.zeros(
        (num_super_chunks, num_seqs + 1),
        dtype=torch.int32,
        device=device,
    )
    chunk_token_counts = torch.empty(
        (num_super_chunks,),
        dtype=torch.int32,
        device=device,
    )
    chunk_num_active = torch.empty(
        (num_super_chunks,),
        dtype=torch.int32,
        device=device,
    )
    chunk_token_indices_packed = torch.empty(
        (num_super_chunks, max_chunk_tokens),
        dtype=torch.int32,
        device=device,
    )

    _make_chunk_metadata_kernel[(num_super_chunks,)](
        seq_starts,
        seq_lens,
        active_seq_indices_padded,
        active_chunk_lens_padded,
        chunk_cu_seqlens_padded,
        chunk_token_counts,
        chunk_num_active,
        chunk_token_indices_packed,
        num_seqs,
        max_chunk_tokens,
        super_chunk_size,
        BLOCK_TOKENS=1024,
    )
    
    if num_seqs == 1 and max_seq_len % super_chunk_size == 0:
        query_packed_flat = query_non_spec.reshape(num_super_chunks, max_chunk_tokens, qk_width)
        key_packed_flat = key_non_spec.reshape_as(query_packed_flat)
        value_packed_flat = value_non_spec.reshape(num_super_chunks, max_chunk_tokens, vv_width)
        g_packed = g.reshape(num_super_chunks, max_chunk_tokens, num_v_heads)
        beta_packed = beta.reshape_as(g_packed)
        z_packed_flat = z_actual.reshape(num_super_chunks, max_chunk_tokens, vv_width)
    else:
        # Internal staging keeps q/k/v/z flattened on the feature axis so the
        # payload kernel can issue wider contiguous copies; outputs are viewed back
        # to [..., heads, head_dim] before returning.
        query_packed_flat = torch.empty(
            (num_super_chunks, max_chunk_tokens, qk_width),
            dtype=query_non_spec.dtype,
            device=device,
        )
        key_packed_flat = torch.empty_like(query_packed_flat)
        value_packed_flat = torch.empty(
            (num_super_chunks, max_chunk_tokens, vv_width),
            dtype=value_non_spec.dtype,
            device=device,
        )
        g_packed = torch.empty(
            (num_super_chunks, max_chunk_tokens, num_v_heads),
            dtype=g.dtype,
            device=device,
        )
        beta_packed = torch.empty_like(g_packed)
        z_packed_flat = torch.empty(
            (num_super_chunks, max_chunk_tokens, vv_width),
            dtype=z_actual.dtype,
            device=device,
        )
        
        
        BLOCK_TOKENS = 32
        _make_chunk_payload_kernel[
            (num_super_chunks, triton.cdiv(max_chunk_tokens, BLOCK_TOKENS))
        ](
            chunk_token_indices_packed,
            chunk_token_counts,
            query_non_spec,
            key_non_spec,
            value_non_spec,
            g,
            beta,
            z_actual,
            query_packed_flat,
            key_packed_flat,
            value_packed_flat,
            g_packed,
            beta_packed,
            z_packed_flat,
            max_chunk_tokens,
            qk_width,
            vv_width,
            num_v_heads,
            BLOCK_ROWS=BLOCK_TOKENS,
            BLOCK_QK_WIDTH=min(triton.next_power_of_2(qk_width), 256),
            BLOCK_VV_WIDTH=min(triton.next_power_of_2(vv_width), 256),
            BLOCK_G_WIDTH=min(triton.next_power_of_2(num_v_heads), 128),
        )

    chunk_token_counts_cpu = chunk_token_counts.cpu().tolist()
    chunk_num_active_cpu = chunk_num_active.cpu().tolist()
    chunk_descriptors = []
    query_chunks = []
    key_chunks = []
    value_chunks = []
    g_chunks = []
    beta_chunks = []
    z_chunks = []

    for chunk_idx, (token_count, num_active) in enumerate(
        zip(chunk_token_counts_cpu, chunk_num_active_cpu)
    ):
        if token_count == 0:
            continue

        chunk_descriptors.append(
            (
                chunk_idx,
                chunk_idx * super_chunk_size,
                active_seq_indices_padded[chunk_idx, :num_active].to(torch.long),
                active_chunk_lens_padded[chunk_idx, :num_active],
                chunk_cu_seqlens_padded[chunk_idx, : num_active + 1],
                chunk_token_indices_packed[chunk_idx, :token_count].to(torch.long),
            )
        )
        query_chunks.append(
            query_packed_flat[chunk_idx : chunk_idx + 1, :token_count].view(
                1, token_count, num_k_heads, head_k_dim
            )
        )
        key_chunks.append(
            key_packed_flat[chunk_idx : chunk_idx + 1, :token_count].view(
                1, token_count, num_k_heads, head_k_dim
            )
        )
        value_chunks.append(
            value_packed_flat[chunk_idx : chunk_idx + 1, :token_count].view(
                1, token_count, num_v_heads, head_v_dim
            )
        )
        g_chunks.append(g_packed[chunk_idx : chunk_idx + 1, :token_count])
        beta_chunks.append(beta_packed[chunk_idx : chunk_idx + 1, :token_count])
        z_chunks.append(
            z_packed_flat[chunk_idx, :token_count].view(
                token_count, num_v_heads, head_v_dim
            )
        )

    return (
        chunk_descriptors,
        query_chunks,
        key_chunks,
        value_chunks,
        g_chunks,
        beta_chunks,
        z_chunks,
    )


class AscendQwen3Next_GatedDeltaNet(Qwen3NextGatedDeltaNet):
    def forward(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ):
        """
        Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection
        """
        debug_kernel = False

        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
        projected_states_ba, _ = self.in_proj_ba(hidden_states)
        num_tokens = projected_states_qkvz.size(0)

        mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat(
            projected_states_qkvz,
            projected_states_ba,
            triton.cdiv(self.num_k_heads, self.tp_size),
            triton.cdiv(self.num_v_heads, self.tp_size),
            self.head_k_dim,
            self.head_v_dim,
        )
        
        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata
        if (attn_metadata is not None):
        # if False:
            assert isinstance(attn_metadata, dict)
            attn_metadata = attn_metadata[self.prefix]
            assert isinstance(attn_metadata, GDNAttentionMetadata)
            if (attn_metadata.num_prefills > 0) and (attn_metadata.num_decodes == 0):
                # logger.info("!!!!!!!!!!!!!! Route to _prefill_forward_core")
                core_attn_out = torch.zeros(
                    (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                if debug_kernel:
                    conv_state, ssm_state = self.kv_cache[forward_context.virtual_engine]
                    conv_state_init, ssm_state_init = conv_state.clone(), ssm_state.clone()
                torch.ops.vllm.gdn_fused_attention_oproj(
                    mixed_qkv,
                    z,
                    b,
                    a,
                    core_attn_out,
                    output,
                    self.prefix,
                )
                if debug_kernel:
                    conv_state_fused, ssm_state_fused = conv_state.clone(), ssm_state.clone()
                    core_attn_out_ref, output_ref = torch.zeros_like(core_attn_out), torch.zeros_like(output)
                    conv_state.copy_(conv_state_init)
                    ssm_state.copy_(ssm_state_init)
                    self._prefill_forward_core(mixed_qkv, z, b, a, core_attn_out_ref, output_ref)
                    torch.testing.assert_close(core_attn_out, core_attn_out_ref, rtol=1e-2, atol=1e-2)
                    torch.testing.assert_close(output[:num_tokens], output_ref[:num_tokens], rtol=1e-2, atol=1e-2)
                    conv_state.copy_(conv_state_fused)
                    ssm_state.copy_(ssm_state_fused)
                    logger.info("!!!!!!!!!!!!!! Layer {self.layer_idx} test passed")
                return

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        # Note: we should not use torch.empty here like other attention backends,
        # see discussions in https://github.com/vllm-project/vllm/pull/28182
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        torch.ops.vllm.gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            self.prefix,
        )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        maybe_save_kv_layer_to_connector("", [])
        z_shape_og = z.shape
        # Reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")

        # logger.info("!!!!!!!!!!!!!!!!!!!! bhy !!!!!!!!!!!!!!!!!!!!!")
        out_proj_bias = None if (self.out_proj.tp_rank > 0 or self.out_proj.skip_bias_add) else self.out_proj.bias
        assert self.out_proj.quant_method is not None
        output_parallel = self.out_proj.quant_method.apply(self.out_proj, core_attn_out, out_proj_bias)
        if self.out_proj.reduce_results and self.out_proj.tp_size > 1:
            output_parallel = tensor_model_parallel_all_reduce(output_parallel)
        output[:num_tokens] = output_parallel
    
    def _prefill_forward_core(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        oproj_out: torch.Tensor,
    ):
        # logger.info("!!!!!!!!!!!!!! start _prefill_forward_core")
        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata
        if attn_metadata is None:
            # V1 profile run
            return

        assert isinstance(attn_metadata, dict)
        attn_metadata = attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        assert attn_metadata.num_prefills > 0 and attn_metadata.num_decodes == 0
        assert attn_metadata.spec_sequence_masks is None

        has_initial_state = attn_metadata.has_initial_state
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
        self_kv_cache = self.kv_cache[forward_context.virtual_engine]
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_tokens = core_attn_out.size(0)
        # logger.info(f"!!!!!!!!!!!!!! _prefill_forward_core: processing {num_tokens} tokens")

        if not enable_sp():
            mixed_qkv = mixed_qkv[:num_actual_tokens]
            b = b[:num_actual_tokens]
            a = a[:num_actual_tokens]

        # ============================================================
        # Linear Attention
        # ============================================================
        conv_weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        conv_weights_T = conv_weights.transpose(0, 1)
        mixed_qkv = torch.ops._C_ascend.causal_conv1d_fn(
            mixed_qkv,
            conv_weights_T,
            self.conv1d.bias,
            activation=self.activation,
            conv_state=self_kv_cache[0],
            has_initial_state=has_initial_state,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            non_spec_query_start_loc=non_spec_query_start_loc,
            pad_slot_id=PAD_SLOT_ID,
        )

        query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(mixed_qkv)
        g, beta = fused_gdn_gating_patch(self.A_log, a, b, self.dt_bias)
        initial_state = ssm_state[non_spec_state_indices_tensor].transpose(-1, -2).contiguous()
        initial_state[~has_initial_state, ...] = 0
        core_attn_out_non_spec, last_recurrent_state = chunk_gated_delta_rule(
            q=query_non_spec,
            k=key_non_spec,
            v=value_non_spec,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=non_spec_query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        ssm_state[non_spec_state_indices_tensor] = (
            last_recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
        )

        if not enable_sp():
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)
        else:
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)[:num_actual_tokens]
        
        # ============================================================
        # Output Projection
        # ============================================================
        maybe_save_kv_layer_to_connector("", [])
        z_shape_og = z.shape
        # Reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")

        out_proj_bias = None if (self.out_proj.tp_rank > 0 or self.out_proj.skip_bias_add) else self.out_proj.bias
        assert self.out_proj.quant_method is not None
        output_parallel = self.out_proj.quant_method.apply(self.out_proj, core_attn_out, out_proj_bias)
        if self.out_proj.reduce_results and self.out_proj.tp_size > 1:
            output_parallel = tensor_model_parallel_all_reduce(output_parallel)
        oproj_out[:num_tokens] = output_parallel

    def _prefill_forward_core_superchunk(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        oproj_out: torch.Tensor,
        super_chunk_size: int = 4096,
        # super_chunk_size: int = 16384,
        # super_chunk_size: int = 32768,
    ):
        if super_chunk_size <= 0:
            raise ValueError(f"super_chunk_size must be > 0, got {super_chunk_size}")

        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata
        if attn_metadata is None:
            # V1 profile run
            return

        assert isinstance(attn_metadata, dict)
        attn_metadata = attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        assert attn_metadata.num_prefills > 0 and attn_metadata.num_decodes == 0
        assert attn_metadata.spec_sequence_masks is None

        has_initial_state = attn_metadata.has_initial_state
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
        assert has_initial_state is not None
        assert non_spec_query_start_loc is not None
        assert non_spec_state_indices_tensor is not None

        self_kv_cache = self.kv_cache[forward_context.virtual_engine]
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_tokens = core_attn_out.size(0)

        if not enable_sp():
            mixed_qkv = mixed_qkv[:num_actual_tokens]
            b = b[:num_actual_tokens]
            a = a[:num_actual_tokens]

        # Flattened prefill inputs across all sequences:
        # mixed_qkv [num_actual_tokens, qkv_dim], z [num_tokens, num_v_heads, head_v_dim],
        # b/a [num_actual_tokens, num_v_heads].
        mixed_qkv_actual = mixed_qkv[:num_actual_tokens]
        b_actual = b[:num_actual_tokens]
        a_actual = a[:num_actual_tokens]
        z_actual = z[:num_actual_tokens]

        seq_starts = non_spec_query_start_loc[:-1]
        seq_lens = non_spec_query_start_loc[1:] - non_spec_query_start_loc[:-1]
        max_seq_len = int(seq_lens.max().item())
        num_seqs = seq_lens.numel()
        num_super_chunks = (max_seq_len + super_chunk_size - 1) // super_chunk_size

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        conv_weights_T = conv_weights.transpose(0, 1)
        out_proj_bias = (
            None
            if (self.out_proj.tp_rank > 0 or self.out_proj.skip_bias_add)
            else self.out_proj.bias
        )
        assert self.out_proj.quant_method is not None

        maybe_save_kv_layer_to_connector("", [])

        mixed_qkv_actual = torch.ops._C_ascend.causal_conv1d_fn(
            mixed_qkv_actual,
            conv_weights_T,
            self.conv1d.bias,
            activation=self.activation,
            conv_state=self_kv_cache[0],
            has_initial_state=has_initial_state,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            non_spec_query_start_loc=non_spec_query_start_loc,
            pad_slot_id=PAD_SLOT_ID,
        )

        # Full-token recurrent inputs after one-time preprocessing:
        # q/k [1, num_actual_tokens, num_k_heads, head_k_dim],
        # v [1, num_actual_tokens, num_v_heads, head_v_dim],
        # g/beta [1, num_actual_tokens, num_v_heads].
        query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(
            mixed_qkv_actual
        )
        g, beta = fused_gdn_gating_patch(self.A_log, a_actual, b_actual, self.dt_bias)
        recurrent_state = ssm_state[non_spec_state_indices_tensor].transpose(-1, -2).contiguous()
        core_stage = torch.empty(
            (num_seqs, num_super_chunks, super_chunk_size, *core_attn_out.shape[1:]),
            dtype=core_attn_out.dtype,
            device=core_attn_out.device,
        )
        oproj_stage = torch.empty(
            (num_seqs, num_super_chunks, super_chunk_size, oproj_out.shape[-1]),
            dtype=oproj_out.dtype,
            device=oproj_out.device,
        )

        (
            chunk_descriptors,
            query_chunks,
            key_chunks,
            value_chunks,
            g_chunks,
            beta_chunks,
            z_chunks,
        ) = make_chunk_data(
            seq_starts=seq_starts,
            seq_lens=seq_lens,
            query_non_spec=query_non_spec,
            key_non_spec=key_non_spec,
            value_non_spec=value_non_spec,
            g=g,
            beta=beta,
            z_actual=z_actual,
            super_chunk_size=super_chunk_size,
        )

        for (
            (
                chunk_idx,
                _chunk_base,
                active_seq_indices,
                active_chunk_lens,
                chunk_cu_seqlens,
                _chunk_token_indices,
            ),
            query_chunk,
            key_chunk,
            value_chunk,
            g_chunk,
            beta_chunk,
            z_chunk,
        ) in zip(
            chunk_descriptors,
            query_chunks,
            key_chunks,
            value_chunks,
            g_chunks,
            beta_chunks,
            z_chunks,
        ):
            # make_chunk_data materializes the local recurrent view once:
            # chunk_cu_seqlens [num_active_seqs + 1] matches
            # active_seq_indices [num_active_seqs], while q/k/v/g/beta/z are
            # already packed to [chunk_num_tokens, ...] in sequence-major order.

            # Cache layout change:
            # ssm_state[...] [num_active_seqs, num_v_heads, head_v_dim, head_k_dim]
            # -> initial_state [num_active_seqs, num_v_heads, head_k_dim, head_v_dim]
            # -> last_recurrent_state with the same kernel layout.
            initial_state = recurrent_state[active_seq_indices].contiguous()
            if chunk_idx == 0:
                chunk_has_initial_state = has_initial_state[active_seq_indices]
                initial_state[~chunk_has_initial_state, ...] = 0
            core_attn_out_chunk, last_recurrent_state = chunk_gated_delta_rule(
                q=query_chunk,
                k=key_chunk,
                v=value_chunk,
                g=g_chunk,
                beta=beta_chunk,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=chunk_cu_seqlens,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            recurrent_state[active_seq_indices] = last_recurrent_state.to(
                recurrent_state.dtype
            )

            # Packed chunk outputs are first written into staged tensors
            # [num_seqs, num_super_chunks, super_chunk_size, ...] using only
            # contiguous slice copies. Final flat varlen layout is restored
            # after all super-chunks complete.
            core_attn_out_chunk = core_attn_out_chunk.squeeze(0)

            # Output projection stays chunk-local:
            # [chunk_num_tokens, num_v_heads, head_v_dim] -> [-1, head_v_dim]
            # -> [chunk_num_tokens, hidden_parallel].
            core_attn_out_chunk_2d = core_attn_out_chunk.reshape(
                -1, core_attn_out_chunk.shape[-1]
            )
            z_chunk_2d = z_chunk.reshape(-1, z_chunk.shape[-1])
            core_attn_out_chunk_2d = self.norm(core_attn_out_chunk_2d, z_chunk_2d)
            core_attn_out_chunk = core_attn_out_chunk_2d.reshape(z_chunk.shape)  # [chunk_num_tokens, num_v_heads, head_v_dim]
            core_attn_out_chunk_2d_ = rearrange(core_attn_out_chunk, "... h d -> ... (h d)") # [chunk_num_tokens, num_v_heads * head_v_dim]

            output_parallel = self.out_proj.quant_method.apply(
                self.out_proj, core_attn_out_chunk_2d_, out_proj_bias
            )
            if self.out_proj.reduce_results and self.out_proj.tp_size > 1:
                output_parallel = tensor_model_parallel_all_reduce(output_parallel)

            # TODO parapllelize in batch
            src_offset = 0
            for seq_idx, chunk_len in zip(
                active_seq_indices.unbind(0), active_chunk_lens.unbind(0)
            ):
                seq_idx_int = int(seq_idx.item())
                chunk_len_int = int(chunk_len.item())
                core_stage[seq_idx_int, chunk_idx, :chunk_len_int].copy_(
                    core_attn_out_chunk[src_offset : src_offset + chunk_len_int]
                )
                oproj_stage[seq_idx_int, chunk_idx, :chunk_len_int].copy_(
                    output_parallel[src_offset : src_offset + chunk_len_int]
                )
                src_offset += chunk_len_int

        ssm_state[non_spec_state_indices_tensor] = (
            recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
        )
        core_stage = core_stage.reshape(
            num_seqs, num_super_chunks * super_chunk_size, *core_attn_out.shape[1:]
        )
        oproj_stage = oproj_stage.reshape(
            num_seqs, num_super_chunks * super_chunk_size, oproj_out.shape[-1]
        )
        # The staged layout is chunk-major inside each sequence; flattening the
        # chunk axes makes each sequence contiguous in time, so the final write
        # back is a single continuous copy per sequence.
        for seq_idx, (seq_start, seq_len) in enumerate(
            zip(seq_starts.unbind(0), seq_lens.unbind(0))
        ):
            seq_start_int = int(seq_start.item())
            seq_len_int = int(seq_len.item())
            core_attn_out[seq_start_int : seq_start_int + seq_len_int].copy_(
                core_stage[seq_idx, :seq_len_int]
            )
            oproj_out[seq_start_int : seq_start_int + seq_len_int].copy_(
                oproj_stage[seq_idx, :seq_len_int]
            )

        if enable_sp() and num_tokens > num_actual_tokens:
            tail_core_attn_out = core_attn_out[num_actual_tokens:num_tokens]
            tail_z = z[num_actual_tokens:num_tokens]
            tail_core_attn_out = tail_core_attn_out.reshape(
                -1, tail_core_attn_out.shape[-1]
            )
            tail_z = tail_z.reshape(-1, tail_z.shape[-1])
            tail_core_attn_out = self.norm(tail_core_attn_out, tail_z)
            tail_core_attn_out = tail_core_attn_out.reshape(
                z[num_actual_tokens:num_tokens].shape
            )
            tail_core_attn_out = rearrange(tail_core_attn_out, "... h d -> ... (h d)")

            output_parallel = self.out_proj.quant_method.apply(
                self.out_proj, tail_core_attn_out, out_proj_bias
            )
            if self.out_proj.reduce_results and self.out_proj.tp_size > 1:
                output_parallel = tensor_model_parallel_all_reduce(output_parallel)
            oproj_out[num_actual_tokens:num_tokens] = output_parallel

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ):
        """
        Core attention computation (called by custom op).
        """
        forward_context = get_forward_context()
        attn_metadata: AttentionMetadata = forward_context.attn_metadata

        if attn_metadata is None:
            # V1 profile run
            return

        assert isinstance(attn_metadata, dict)
        attn_metadata = attn_metadata[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        has_initial_state = attn_metadata.has_initial_state
        spec_query_start_loc = attn_metadata.spec_query_start_loc
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache[forward_context.virtual_engine]
        conv_state = self_kv_cache[0].transpose(-1, -2)
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_accepted_tokens = attn_metadata.num_accepted_tokens

        if not enable_sp():
            mixed_qkv = mixed_qkv[:num_actual_tokens]
            b = b[:num_actual_tokens]
            a = a[:num_actual_tokens]

        # 1. Convolution sequence transformation
        conv_weights = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                mixed_qkv_non_spec = None
            else:
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
        else:
            mixed_qkv_spec = None
            mixed_qkv_non_spec = mixed_qkv

        # 1.1: Process the multi-query part
        if spec_sequence_masks is not None:
            mixed_qkv_spec = causal_conv1d_update(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=spec_state_indices_tensor[:, 0][: attn_metadata.num_spec_decodes],
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=spec_state_indices_tensor.size(-1),
                validate_data=False,
            )

        # 1.2: Process the remaining part
        if attn_metadata.num_prefills > 0:
            if mixed_qkv_non_spec is not None:
                conv_weights_T = conv_weights.transpose(0, 1)
                mixed_qkv_non_spec = torch.ops._C_ascend.causal_conv1d_fn(
                    mixed_qkv_non_spec,
                    conv_weights_T,
                    self.conv1d.bias,
                    activation=self.activation,
                    conv_state=self_kv_cache[0],
                    has_initial_state=has_initial_state,
                    non_spec_state_indices_tensor=non_spec_state_indices_tensor,
                    non_spec_query_start_loc=non_spec_query_start_loc,
                    pad_slot_id=PAD_SLOT_ID,
                )
        elif attn_metadata.num_decodes > 0:
            mixed_qkv_non_spec = causal_conv1d_update(
                mixed_qkv_non_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=non_spec_state_indices_tensor[: attn_metadata.num_actual_tokens],
                validate_data=True,
            )
        else:
            mixed_qkv_non_spec = None
        query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
        query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(mixed_qkv_non_spec)
        g, beta = fused_gdn_gating_patch(self.A_log, a, b, self.dt_bias)
        if spec_sequence_masks is not None:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                g_spec = g
                beta_spec = beta
                g_non_spec = None
                beta_non_spec = None
            else:
                g_spec = g.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                g_non_spec = g.index_select(1, non_spec_token_indx)
                beta_non_spec = beta.index_select(1, non_spec_token_indx)
        else:
            g_spec = None
            beta_spec = None
            g_non_spec = g
            beta_non_spec = beta

            # 2. Recurrent attention
            # 2.1: Process the multi-query part
        if spec_sequence_masks is not None:
            cu_seqlens = spec_query_start_loc[: attn_metadata.num_spec_decodes + 1]
            actual_seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            query_spec = l2norm_fwd(query_spec)
            key_spec = l2norm_fwd(key_spec)
            core_attn_out_spec = torch_npu.npu_recurrent_gated_delta_rule(
                query=query_spec.squeeze(0),
                key=key_spec.squeeze(0),
                value=value_spec.squeeze(0),
                g=g_spec.squeeze(0),
                beta=beta_spec.squeeze(0),
                state=ssm_state,
                scale=key_spec.shape[-1] ** -0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=spec_state_indices_tensor.flatten(),
                num_accepted_tokens=num_accepted_tokens.to(torch.int32),
            ).unsqueeze(0)
        else:
            core_attn_out_spec, last_recurrent_state = None, None

        # 2.2: Process the remaining part
        if attn_metadata.num_prefills > 0:
            initial_state = ssm_state[non_spec_state_indices_tensor].transpose(-1, -2).contiguous()

            initial_state[~has_initial_state, ...] = 0
            (
                core_attn_out_non_spec,
                last_recurrent_state,
            ) = chunk_gated_delta_rule(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_non_spec,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=non_spec_query_start_loc,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            ssm_state[non_spec_state_indices_tensor] = (
                last_recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
            )

        elif attn_metadata.num_decodes > 0:
            cu_seqlens = non_spec_query_start_loc[: attn_metadata.num_decodes + 1]
            actual_seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            query_non_spec = l2norm_fwd(query_non_spec)
            key_non_spec = l2norm_fwd(key_non_spec)
            core_attn_out_non_spec = torch_npu.npu_recurrent_gated_delta_rule(
                query=query_non_spec.squeeze(0),
                key=key_non_spec.squeeze(0),
                value=value_non_spec.squeeze(0),
                g=g_non_spec.squeeze(0),
                beta=beta_non_spec.squeeze(0),
                state=ssm_state,
                scale=key_non_spec.shape[-1] ** -0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=non_spec_state_indices_tensor,
            ).unsqueeze(0)
        else:
            core_attn_out_non_spec, last_recurrent_state = None, None

        # 3. Merge core attention output
        if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
            merged_out = torch.empty(
                (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
                dtype=core_attn_out_non_spec.dtype,
                device=core_attn_out_non_spec.device,
            )
            merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
            merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
            if not enable_sp():
                core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)
            else:
                core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)[:num_actual_tokens]
        elif spec_sequence_masks is not None:
            if not enable_sp():
                core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
            else:
                core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)[:num_actual_tokens]
        else:
            if not enable_sp():
                core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)
            else:
                core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)[:num_actual_tokens]


Qwen3NextGatedDeltaNet.forward = AscendQwen3Next_GatedDeltaNet.forward
Qwen3NextGatedDeltaNet._forward_core = AscendQwen3Next_GatedDeltaNet._forward_core
Qwen3NextGatedDeltaNet._prefill_forward_core = AscendQwen3Next_GatedDeltaNet._prefill_forward_core
Qwen3NextGatedDeltaNet._prefill_forward_core_superchunk = (
    AscendQwen3Next_GatedDeltaNet._prefill_forward_core_superchunk
)

def gdn_fused_attention_oproj(
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    oproj_out: torch.Tensor,
    layer_name: str,
) -> None:
    """
    Custom op for the core attention computation.
    Only handles the convolution + recurrent attention part.
    Input/output projections are handled outside this op.
    """
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._prefill_forward_core_superchunk(
        mixed_qkv=mixed_qkv,
        z=z,
        b=b,
        a=a,
        core_attn_out=core_attn_out,
        oproj_out=oproj_out,
    )


def gdn_fused_attention_oproj_fake(
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
) -> None:
    """Fake implementation for torch.compile."""
    return


direct_register_custom_op(
    op_name="gdn_fused_attention_oproj",
    op_func=gdn_fused_attention_oproj,
    mutates_args=["core_attn_out", "oproj_out"],
    fake_impl=gdn_fused_attention_oproj_fake,
)
