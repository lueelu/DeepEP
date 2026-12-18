# Third-party source notices

These notices are reproduced from the listed files in lueelu/DeepEP at
commit `b4adf14e8e5195a57b354c177830bd8cba8c5174`. File paths are relative
to the repository root. The original notices and licenses continue to apply
to the corresponding third-party material. The project header covers project
changes only.

The CANN license text is distributed as `cann.LICENSE`. The CatCCOS overlay
also retains its own `experiments/ep_gmm_fused/csrc/catccos_overlay/LICENSE`
in the source tree.

## Notice 1

- `cmake/ascend/ascend.cmake`
- `cmake/ascend/func.cmake`

```text
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Modified by zhu-mingzhe71 2026
```

## Notice 2

- `csrc/direct/bindings/pybind.cpp`
- `csrc/direct/runtime/buffer_runtime.cpp`
- `csrc/direct/runtime/buffer_runtime.h`

```text
/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
```

## Notice 3

- `deep_ep/utils/envs.py`
- `deep_ep/utils/math.py`
- `deep_ep/utils/testing.py`

```text
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
```

## Notice 4

- `experiments/ep_gmm_fused/csrc/CMakeLists.txt`
- `experiments/ep_gmm_fused/csrc/all_to_allv_grouped_mat_mul_udma/ascend950/CMakeLists.txt`
- `experiments/ep_gmm_fused/csrc/grouped_mat_mul_all_to_allv_udma/ascend950/CMakeLists.txt`
- `experiments/ep_gmm_fused/python/deep_ep_experimental/ep_gmm_fused/__init__.py`
- `experiments/ep_gmm_fused/python/deep_ep_experimental/ep_gmm_fused/_build_versions.py`
- `experiments/ep_gmm_fused/python/deep_ep_experimental/ep_gmm_fused/_version.py`
- `experiments/ep_gmm_fused/python/deep_ep_experimental/ep_gmm_fused/ops.py`
- `experiments/ep_gmm_fused/python/deep_ep_experimental/ep_gmm_fused/routing.py`
- `experiments/ep_gmm_fused/python/deep_ep_experimental/ep_gmm_fused/runtime.py`
- `experiments/ep_gmm_fused/python/deep_ep_experimental/ep_gmm_fused/tiling.py`

```text
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Modified by zhu-mingzhe71 2026
```

## Notice 5

- `experiments/ep_gmm_fused/csrc/all_to_allv_grouped_mat_mul_udma/ascend950/all_to_allv_grouped_mat_mul_udma.cpp`
- `experiments/ep_gmm_fused/csrc/all_to_allv_grouped_mat_mul_udma/ascend950/all_to_allv_grouped_mat_mul_udma_device.hpp`
- `experiments/ep_gmm_fused/csrc/all_to_allv_grouped_mat_mul_udma/ascend950/udma_runtime.cpp`
- `experiments/ep_gmm_fused/csrc/all_to_allv_grouped_mat_mul_udma/ascend950/udma_runtime.hpp`
- `experiments/ep_gmm_fused/csrc/grouped_mat_mul_all_to_allv_udma/ascend950/grouped_mat_mul_all_to_allv_udma.cpp`
- `experiments/ep_gmm_fused/csrc/grouped_mat_mul_all_to_allv_udma/ascend950/grouped_mat_mul_all_to_allv_udma_device.hpp`
- `experiments/ep_gmm_fused/csrc/tiling_validation.hpp`

```text
/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
// Modified by zhu-mingzhe71 2026
```

## Notice 6

- `experiments/ep_gmm_fused/csrc/catccos_overlay/README.md`

```text
<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Modified by zhu-mingzhe71 2026
-->
```

## Notice 7

- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/comm/block/comm_block_mte_udma.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/comm/block/comm_block_remote_copy.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/comm/block/comm_block_scheduler_gmm_alltoallv_target_order.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/comm/tile/tile_remote_copy.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/comm/tile/tile_remote_copy_udma_2d.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/dgemm/alltoallv_allgather_problem_shape.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/dgemm/block/block_scheduler_alltoallv_allgather.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/dgemm/block/block_scheduler_gmm_alltoallv_target_order.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/dgemm/kernel/grouped_matmul_alltoallv_tla.hpp`
- `experiments/ep_gmm_fused/csrc/catccos_overlay/include/catccos/dgemm/moe_route_metadata.hpp`

```text
/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See csrc/catccos_overlay/LICENSE in the source tree and licenses/catccos/LICENSE in the wheel.
 */
// Modified by zhu-mingzhe71 2026
```

## Notice 8

- `experiments/ep_gmm_fused/csrc/extension.cpp`

```text
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Modified by zhu-mingzhe71 2026
```

## Notice 9

- `experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/block_mmad_a8w4.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/block_mmad_mx.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/catlass_gmm/block_mmad_a8w4.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/catlass_gmm/block_mmad_mx.hpp`

```text
/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026
```

## Notice 10

- `experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/block_prologue_a8w4.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_constants.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_exception_dump_policy.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_gmm_common.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_peermem.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_types.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_utils.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/epilogue/activation/activation_common.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/epilogue/block_epilogue_activation_mx_quant.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/epilogue/block_epilogue_ub_layout.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/mc2_common/mc2_exception_dump.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/mega_moe_arch35.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w8.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/catlass_gmm/block_prologue_a8w4.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/common/mega_moe_constants.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/common/mega_moe_exception_dump_policy.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/common/mega_moe_gmm_common.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/common/mega_moe_peermem.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/common/mega_moe_types.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/common/mega_moe_utils.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/epilogue/block_epilogue_activation_mx_quant.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/mega_moe_arch35.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/mega_moe_wave_a8w8.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/stage/mega_moe_gmm1_a8w8.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/stage/mega_moe_gmm1_activation.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/stage/mega_moe_gmm2_a8w8.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/stage/mega_moe_gmm2_combine.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/stage/mega_moe_token_dispatch.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/stage/mega_moe_unpermute.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/stage/mega_moe_workspace_reset.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_gmm1_activation.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_token_dispatch.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_unpermute.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_workspace_reset.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_constants.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_gmm_common.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_peermem.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_types.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_utils.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/epilogue/activation/activation_common.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/epilogue/block_epilogue_ub_layout.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp`

```text
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026
```

## Notice 11

- `experiments/megamoe/csrc/kernels/mega_moe/mc2_common/mc2_kernel_utils.hpp`

```text
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026
```

## Notice 12

- `experiments/megamoe/csrc/kernels/mega_moe/mc2_common/mc2_moe_context.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe/quantized/mc2_common/mc2_moe_context.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/mc2_common/mc2_moe_context.hpp`

```text
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026
```

## Notice 13

- `experiments/megamoe/csrc/kernels/mega_moe/mc2_common/quantize_functions.hpp`

```text
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026
```

## Notice 14

- `experiments/megamoe/csrc/kernels/mega_moe/quantized/catlass_gmm/packed_weight_tiles.hpp`

```text
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
```

## Notice 15

- `experiments/megamoe/csrc/kernels/mega_moe/quantized/common/mega_moe_wave_schedule.hpp`

```text
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
// See third-party/cann.LICENSE. Modified by SimpleBright_Man 2026.
```

## Notice 16

- `experiments/megamoe/csrc/kernels/mega_moe/quantized/epilogue/quant/deepinfer_swiglu_quant.hpp`

```text
// DeepInfer compatibility: FP32 SwiGLU -> MXFP8, without an intermediate BF16 rounding.
// Scale rounding follows DeepGEMM-Ascend simd/mega_moe.hpp (MIT), adapted to separate
// gate/up UB tiles and compact row-major SF. Scheduling and completion remain with the caller.
```

## Notice 17

- `experiments/megamoe/csrc/kernels/mega_moe/quantized/mega_moe_optimized_tiling.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_common/mega_moe_tiling.hpp`
- `experiments/megamoe/csrc/mega_moe_quantized_tiling.hpp`

```text
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026
```

## Notice 18

- `experiments/megamoe/csrc/kernels/mega_moe/quantized/stage/mega_moe_unpermute_fused.hpp`

```text
// Copyright (c) 2026, Lu Lu
// BF16 register unpack/pack adapted from DeepGEMM-Ascend simd/mega_moe.hpp.
// Copyright (c) 2026 DeepSeek. MIT License:
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
```

## Notice 19

- `experiments/megamoe/csrc/kernels/mega_moe_urma/catlass_gmm/block_mmad_a8w4.hpp`

```text
/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * third-party/cann.LICENSE for the full text of the License.
 */
// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026
```

## Notice 20

- `experiments/megamoe/csrc/kernels/mega_moe_urma/catlass_gmm/block_prologue_a8w4.hpp`
- `experiments/megamoe/csrc/kernels/mega_moe_urma/epilogue/block_epilogue_activation_mx_quant.hpp`

```text
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026
```
