"""Performance reference for the Dispatch/Combine V2 Decode path."""

from .cascade import CascadeReference


# ScalarType and runtime codes used by the moe_test Decode operator bindings.
_FP8_E4M3 = 24
_E8M0 = 293


def validate_decode_case(config):
    model = config["model"]
    activation = model.get("activation", "swiglu")
    route_mode = model.get("topk_weights_type", int(activation == "gelu"))
    if (
        activation not in ("swiglu", "gelu")
        or type(route_mode) is not int
        or route_mode not in (0, 1)
        or model.get("activation_clamp") is not None
        or model["num_shared_experts"] != 0
    ):
        raise ValueError(
            "Decode comparison requires unclamped SwiGLU or GELU, route weights 0/1 and zero shared experts"
        )
    mma_type = model.get("mma_type", "fp8xfp4")
    if mma_type not in ("fp8xfp4", "fp8xfp8"):
        raise ValueError("Decode comparison supports A8W4 and A8W8")
    # Match moe_test --stage auto so a regression run stays on the Decode workload.
    if max(config["bs_values"]) > 512 or model["num_topk"] > 16 or model["num_experts"] > 1024:
        raise ValueError("Decode comparison requires per-rank BS <= 512, TopK <= 16 and experts <= 1024")


def uses_fused_gmm1(model):
    """Whether Decode can use one fused GMM1+activation+quant kernel.

    Fused kernels take no route weights. The GELU fusion also needs both MX
    operands in FP8, so A8W4 GELU falls back to separate GMM1, activation
    quant and GMM2.
    """
    activation = model.get("activation", "swiglu")
    route_mode = model.get("topk_weights_type", int(activation == "gelu"))
    return route_mode == 0 and (activation != "gelu" or model.get("mma_type", "fp8xfp4") == "fp8xfp8")


def load_fused_gelu_op():
    try:
        from cann_ops_transformer.ops import grouped_matmul_activation_quant
    except ImportError as error:
        raise RuntimeError(
            "GELU Decode requires cann_ops_transformer.ops.grouped_matmul_activation_quant "
            "from a compatible CANN ops-transformer installation"
        ) from error
    return grouped_matmul_activation_quant


class DecodeCascade(CascadeReference):
    """Use MegaMoE's raw weights with the Decode communication and fused FFN operators."""

    def __init__(self, model, raw, *, host_group):
        super().__init__(model, raw, host_group=host_group)
        pg = self.dist.group.WORLD._get_backend(self.torch.device("npu"))
        comm = pg.get_hccl_comm_name(self.rank, init_comm=True)
        if not comm:
            raise RuntimeError("Decode cascade could not initialize its HCCL communication domain")
        self.communication = dict(
            group_ep=comm,
            ep_world_size=self.world,
            ep_rank_id=self.rank,
            tp_world_size=1,
            moe_expert_num=self.experts,
            expert_shard_type=0,
            shared_expert_num=1,
            shared_expert_rank_num=0,
        )
        self.gmm1, self.gmm1_options = self._prepare_gmm1()

    def _fused_gmm1_available(self):
        return uses_fused_gmm1(dict(
            activation=self.activation,
            topk_weights_type=self.topk_weights_type,
            mma_type=self.mma_type,
        ))

    def _prepare_gmm1(self):
        if not self._fused_gmm1_available():
            return None, None
        weight, scale = self.weights[0]
        if self.activation == "gelu":
            weight = weight.view(self.torch.uint8).contiguous().view(self.fp8)
            nz_weight = self.npu.npu_format_cast(weight, 29, customize_dtype=self.fp8)
            options = dict(
                weight=[nz_weight],
                weight_scale=[scale.contiguous().view(self.e8m0)],
                activation_type="gelu_tanh",
                group_list_type=1,
                quant_mode="mx",
                y_dtype=self.fp8,
                weight_scale_dtype=_E8M0,
                x_scale_dtype=_E8M0,
            )
            return load_fused_gelu_op(), options
        options = dict(
            weight=[weight],
            weight_scale=[scale.view(self.e8m0)],
            dequant_mode=2,
            dequant_dtype=self.torch.float32,
            quant_mode=2,
            quant_dtype=_FP8_E4M3,
            group_list_type=1,
            weight_scale_dtype=self.e8m0_operator,
            x_scale_dtype=self.e8m0_operator,
        )
        if self.mma_type != "fp8xfp8":
            options["weight_dtype"] = self.fp4
        return self.npu.npu_grouped_matmul_swiglu_quant_v2, options

    def forward(self, x, ids, weights, *, input_kind, quantized=None):
        """Run one Decode forward and return the local BF16 output."""
        output, _ = self.forward_with_counts(x, ids, weights, input_kind=input_kind, quantized=quantized)
        return output

    def forward_with_counts(self, x, ids, weights, *, input_kind, quantized=None):
        """Return BF16 outputs and the int64 per-expert counts from Dispatch V2."""
        if input_kind == "bf16":
            data, scale = self._quantize(x)
        elif input_kind == "fp8":
            data, scale = self._fp8_input(quantized)
        else:
            raise ValueError("Decode input_kind must be bf16 or fp8")
        npu = self.npu
        global_bs = ids.shape[0] * self.world
        # quant_mode=4（MX）把预量化的 FP8 数据与每 32 块 E8M0 scale 作为 MX 负载原样路由；
        # quant_mode=0 下 FP8 x 的 scale 布局不在 950 的 tiling 支持范围内，会报
        # 561002（Get WinSize failed）。与 moe_test 钉住的 Decode 参考实现保持一致。
        expanded, expanded_scale, assist, counts, ep_counts, tp_counts, _ = npu.npu_moe_distribute_dispatch_v2(
            x=data,
            scales=scale.flatten(1),
            x_dtype=_FP8_E4M3,
            scales_dtype=_E8M0,
            expert_ids=ids,
            x_active_mask=None,
            expert_token_nums_type=1,
            quant_mode=4,
            global_bs=global_bs,
            y_dtype=_FP8_E4M3,
            **self.communication,
        )
        expanded_scale = expanded_scale.reshape(expanded.shape[0], self.hidden // 64, 2)
        if self.gmm1 is not None:
            intermediate, intermediate_scale = self.gmm1(
                x=expanded,
                x_scale=expanded_scale,
                group_list=counts,
                **self.gmm1_options,
            )
            output = self._gmm(intermediate, intermediate_scale, counts, self.weights[1])
        else:
            route_weights = (
                self._expanded_route_weights(
                    ids, weights.to(self.torch.float32), counts, expanded.shape[0]
                )
                if self.topk_weights_type else None
            )
            first = self._gmm(expanded, expanded_scale, counts, self.weights[0])
            activated, activated_scale = self._activation_quantize(first, route_weights)
            output = self._gmm(activated, activated_scale, counts, self.weights[1])
        # Early weighting already applied inside the FFN, so Combine adds units.
        combine_scales = self.torch.ones_like(weights) if self.topk_weights_type else weights
        combined = npu.npu_moe_distribute_combine_v2(
            expand_x=output,
            expert_ids=ids,
            assist_info_for_combine=assist,
            ep_send_counts=ep_counts,
            expert_scales=combine_scales,
            shared_expert_x=None,
            x_active_mask=None,
            tp_send_counts=tp_counts,
            global_bs=global_bs,
            comm_quant_mode=0,
            **self.communication,
        )
        return combined, counts
