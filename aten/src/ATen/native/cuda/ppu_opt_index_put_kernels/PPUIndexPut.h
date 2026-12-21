#pragma once

#if defined(USE_PPU)

#include <ATen/core/ATen_fwd.h>
#include <c10/util/ArrayRef.h>
#include <cstdint>
#include <optional>

namespace at {
class TensorIterator;
}

namespace at::native::ppu_index_put_opt {

// Performance fast paths for _index_put_impl_ on PPU (sm89), following the
// ppu_opt_index_add_kernels module pattern (PR flytiger-eco/pytorch-for-sail#142):
//  - accumulate=True : sort-free paired fp16/bf16 atomicAdd (one 4B atomic per pair),
//    hooked at the top of index_put_with_sort_kernel.
//  - accumulate=False: vectorized 16B row-copy for a single 1D row index,
//    hooked at the top of index_put_kernel (iterator path).
// Both return false when the structure is not eligible; native routing must then run.
// Disable switch: PYTORCH_DISABLE_PPU_INDEX_PUT_OPT=1.
bool try_launch_index_put_accum_opt(
    Tensor& self,
    const at::List<std::optional<Tensor>>& indices,
    const Tensor& value,
    bool accumulate,
    bool unsafe);

bool try_launch_index_put_copy_iter(
    TensorIterator& iter,
    IntArrayRef index_size,
    IntArrayRef index_stride);

// Sorted-path fast path: hooked inside index_put_with_sort_kernel right after
// the native cub radix sort. Replaces indexing_backward_kernel with a
// block-per-destination-row vectorized kernel that is bitwise-identical to the
// native one (same duplicate order, fp32 accumulate, per-duplicate rounding),
// so it is safe under torch.use_deterministic_algorithms(True).
bool try_launch_index_put_sorted_opt(
    const Tensor& sorted_indices,
    const Tensor& orig_indices,
    const Tensor& value,
    Tensor& self,
    const Tensor& orig_self,
    int64_t num_indices,
    int64_t sliceSize,
    int64_t nElemBefore,
    bool accumulate);

} // namespace at::native::ppu_index_put_opt

#endif