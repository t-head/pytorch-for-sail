#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/cuda/ppu_opt_index_put_kernels/PPUIndexPut.h>

#if defined(USE_PPU)

#include <ATen/Context.h>
#include <ATen/Dispatch.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/TensorIterator.h>
#include <ATen/core/List.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/cuda/KernelUtils.cuh>
#include <ATen/ops/_assert_async.h>
#include <ATen/ops/ge.h>
#include <ATen/ops/lt.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/util/Exception.h>
#include <c10/util/env.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace at::native::ppu_index_put_opt {

inline constexpr int kIndexPutThreads = 256;
inline constexpr int kIndexPutBlocksPerSM = 8;

static bool index_put_opt_enabled() {
  static const bool enabled =
      !c10::utils::check_env("PYTORCH_DISABLE_PPU_INDEX_PUT_OPT").value_or(false);
  return enabled;
}

static bool index_put_opt_device_ok(c10::DeviceIndex device) {
  // Query the tensor's device, not the current device (heterogeneous multi-GPU).
  const auto* prop = at::cuda::getDeviceProperties(device);
  return prop->major == 8 && prop->minor == 9;
}

static int index_put_blocks(int64_t work) {
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  return static_cast<int>(std::min<int64_t>(
      (work + kIndexPutThreads - 1) / kIndexPutThreads,
      std::min<int64_t>(
          static_cast<int64_t>(prop->multiProcessorCount) * kIndexPutBlocksPerSM,
          prop->maxGridSize[0])));
}

template <typename scalar_t>
struct IndexPutAtomicTraits;

template <>
struct IndexPutAtomicTraits<at::Half> {
  using native_type = __half;
  using pair_type = __half2;
};

template <>
struct IndexPutAtomicTraits<at::BFloat16> {
  using native_type = __nv_bfloat16;
  using pair_type = __nv_bfloat162;
};

static_assert(sizeof(__half2) == sizeof(uint32_t));
static_assert(sizeof(__nv_bfloat162) == sizeof(uint32_t));

// accumulate=True fast path: no radix sort and no destination reads.
// Each thread adds one fp16/bf16 pair with a single 4B SDK pair atomicAdd.
// Duplicate destination rows contend in L2 instead of being serialized per warp.
template <typename scalar_t, typename offset_t, typename index_t>
__global__ void index_put_accumulate_pair_kernel(
    scalar_t* self,
    const typename IndexPutAtomicTraits<scalar_t>::pair_type* value,
    const index_t* index,
    offset_t pairs,
    offset_t half_width,
    offset_t self_rows) {
  using pair_t = typename IndexPutAtomicTraits<scalar_t>::pair_type;
  const offset_t grid_stride = static_cast<offset_t>(blockDim.x) * gridDim.x;
  for (offset_t q = static_cast<offset_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       q < pairs; q += grid_stride) {
    const offset_t row = q / half_width;
    const offset_t column = (q % half_width) * 2;
    const int64_t raw = static_cast<int64_t>(index[row]);
    // Remainder wrap matches native wrapIndexOnce (index.remainder(dim_size)),
    // which wraps even under unsafe=True; the safe-path range check runs on
    // the host via _assert_async before launch.
    const int64_t rows64 = static_cast<int64_t>(self_rows);
    int64_t dst = raw % rows64;
    if (dst < 0) {
      dst += rows64;
    }
    const offset_t offset =
        static_cast<offset_t>(dst) * (half_width * 2) + column;
    // Use the SDK pair overload without adding assembly or changing SDK gates.
    atomicAdd(reinterpret_cast<pair_t*>(self + offset), value[q]);
  }
}

// O(n) duplicate screen for the accumulate pair fast path. Native accumulate
// always sorts and reduces each destination row in a fixed order, so it is
// bitwise reproducible run to run; pair atomics make the summation order (and
// therefore the per-add bf16/fp16 rounding) scheduling-dependent. Any row
// claimed twice raises the device flag and the caller keeps the deterministic
// native sort path. The wrap must match index_put_accumulate_pair_kernel
// (remainder, which also covers deep negative indices under unsafe=True) so the
// screen claims exactly the rows the kernel would touch.
template <typename index_t>
__global__ void index_put_accumulate_dup_detect_kernel(
    const index_t* index,
    int64_t n,
    int64_t self_rows,
    int32_t* seen,
    int32_t* flag) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       q < n; q += stride) {
    const int64_t raw = static_cast<int64_t>(index[q]);
    int64_t dst = raw % self_rows;
    if (dst < 0) {
      dst += self_rows;
    }
    if (atomicAdd(&seen[dst], 1) > 0) {
      atomicExch(flag, 1);
    }
  }
}

// accumulate=False fast path: pure row permutation copy with 16B vector accesses.
// Only eligible for duplicate-free indices: with duplicates the native iterator
// path is a scheduling-dependent "one write wins" race, and this kernel's
// different thread mapping would pick a different winner (bitwise divergence).
// Callers must screen duplicates out via index_put_copy_has_duplicates first.
// Bounds and negative-index wrapping match the native gpu_index_kernel assert.
template <typename offset_t, typename index_t>
__global__ void index_put_copy_kernel(
    uint4* self,
    const uint4* value,
    const index_t* index,
    offset_t chunks,
    offset_t chunks_per_row,
    offset_t self_row_chunks,
    offset_t self_rows) {
  const offset_t grid_stride = static_cast<offset_t>(blockDim.x) * gridDim.x;
  for (offset_t q = static_cast<offset_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       q < chunks; q += grid_stride) {
    const offset_t row = q / chunks_per_row;
    const offset_t chunk = q % chunks_per_row;
    const int64_t raw = static_cast<int64_t>(index[row]);
    CUDA_KERNEL_ASSERT(raw >= -static_cast<int64_t>(self_rows) &&
                       raw < static_cast<int64_t>(self_rows));
    const int64_t dst = raw < 0 ? raw + static_cast<int64_t>(self_rows) : raw;
    self[static_cast<offset_t>(dst) * self_row_chunks + chunk] = value[q];
  }
}

// O(n) duplicate screen for the copy fast path. Each destination row claims a
// slot with atomicAdd; any row claimed twice raises the device flag. The host
// reads the flag (one small sync) and falls back to the native iterator kernel
// when duplicates exist, because the native race winner cannot be reproduced.
template <typename index_t>
__global__ void index_put_copy_dup_detect_kernel(
    const index_t* index,
    int64_t n,
    int64_t self_rows,
    int32_t* seen,
    int32_t* flag) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       q < n; q += stride) {
    const int64_t raw = static_cast<int64_t>(index[q]);
    CUDA_KERNEL_ASSERT(raw >= -self_rows && raw < self_rows);
    const int64_t dst = raw < 0 ? raw + self_rows : raw;
    if (atomicAdd(&seen[dst], 1) > 0) {
      atomicExch(flag, 1);
    }
  }
}

// Shared scratch for the duplicate screens: a per-destination-row claim counter
// plus a device flag. Returns false when the screen must not run, in which case
// the caller has to fall back to native: during CUDA graph capture the flag
// readback would be an illegal host sync, and an OOM must not fail an op that
// native could run.
static bool alloc_dup_screen(
    int64_t self_rows,
    c10::DeviceIndex device,
    at::Tensor& seen,
    at::Tensor& flag) {
  const auto stream = at::cuda::getCurrentCUDAStream(device);
  if (c10::cuda::captureStatusMayInitCtx(stream) !=
      c10::cuda::CaptureStatus::None) {
    return false;
  }
  try {
    seen = at::zeros({self_rows}, at::TensorOptions()
        .dtype(at::kInt).device(at::kCUDA, device));
    flag = at::zeros({1}, at::TensorOptions()
        .dtype(at::kInt).device(at::kCUDA, device));
  } catch (const c10::OutOfMemoryError&) {
    // Screen buffer (4B/row, <= 1/4 of self's footprint) does not fit.
    return false;
  }
  return true;
}

// Returns true when the index contains duplicate destination rows (or the
// screen could not run). On true the caller must use the native path.
static bool index_put_copy_has_duplicates(
    const void* index_ptr,
    int64_t n,
    int64_t self_rows,
    bool index_is_int,
    int blocks,
    c10::DeviceIndex device) {
  if (n <= 1) {
    return false; // a single index cannot duplicate
  }
  at::Tensor seen;
  at::Tensor flag;
  if (!alloc_dup_screen(self_rows, device, seen, flag)) {
    return true;
  }
  const auto stream = at::cuda::getCurrentCUDAStream(device);
  if (index_is_int) {
    index_put_copy_dup_detect_kernel<int32_t><<<blocks, kIndexPutThreads, 0, stream>>>(
        static_cast<const int32_t*>(index_ptr), n, self_rows,
        seen.mutable_data_ptr<int32_t>(), flag.mutable_data_ptr<int32_t>());
  } else {
    index_put_copy_dup_detect_kernel<int64_t><<<blocks, kIndexPutThreads, 0, stream>>>(
        static_cast<const int64_t*>(index_ptr), n, self_rows,
        seen.mutable_data_ptr<int32_t>(), flag.mutable_data_ptr<int32_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return flag.cpu().item<int32_t>() != 0;
}

// Returns true when the index contains duplicate destination rows (or the
// screen could not run). On true the caller must use the native sort path,
// which reduces every row in sorted order and stays bitwise reproducible.
static bool index_put_accumulate_has_duplicates(
    const void* index_ptr,
    int64_t n,
    int64_t self_rows,
    bool index_is_int,
    int blocks,
    c10::DeviceIndex device) {
  if (n <= 1) {
    return false; // a single index cannot duplicate
  }
  at::Tensor seen;
  at::Tensor flag;
  if (!alloc_dup_screen(self_rows, device, seen, flag)) {
    return true;
  }
  const auto stream = at::cuda::getCurrentCUDAStream(device);
  if (index_is_int) {
    index_put_accumulate_dup_detect_kernel<int32_t><<<blocks, kIndexPutThreads, 0, stream>>>(
        static_cast<const int32_t*>(index_ptr), n, self_rows,
        seen.mutable_data_ptr<int32_t>(), flag.mutable_data_ptr<int32_t>());
  } else {
    index_put_accumulate_dup_detect_kernel<int64_t><<<blocks, kIndexPutThreads, 0, stream>>>(
        static_cast<const int64_t*>(index_ptr), n, self_rows,
        seen.mutable_data_ptr<int32_t>(), flag.mutable_data_ptr<int32_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return flag.cpu().item<int32_t>() != 0;
}

template <typename scalar_t, typename offset_t, typename index_t>
static void launch_accumulate_pair(
    Tensor& self,
    const Tensor& value,
    const Tensor& index,
    int64_t pairs,
    int64_t half_width,
    int blocks) {
  using pair_t = typename IndexPutAtomicTraits<scalar_t>::pair_type;
  const auto stream = at::cuda::getCurrentCUDAStream(self.get_device());
  index_put_accumulate_pair_kernel<scalar_t, offset_t, index_t>
      <<<blocks, kIndexPutThreads, 0, stream>>>(
          self.mutable_data_ptr<scalar_t>(),
          reinterpret_cast<const pair_t*>(value.const_data_ptr<scalar_t>()),
          index.const_data_ptr<index_t>(),
          static_cast<offset_t>(pairs),
          static_cast<offset_t>(half_width),
          static_cast<offset_t>(self.size(0)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
static void dispatch_accumulate(
    Tensor& self,
    const Tensor& value,
    const Tensor& index,
    int64_t pairs,
    int64_t half_width,
    int blocks,
    bool use_32bit) {
  if (index.scalar_type() == at::kInt) {
    if (use_32bit) {
      launch_accumulate_pair<scalar_t, uint32_t, int32_t>(
          self, value, index, pairs, half_width, blocks);
    } else {
      launch_accumulate_pair<scalar_t, uint64_t, int32_t>(
          self, value, index, pairs, half_width, blocks);
    }
  } else {
    if (use_32bit) {
      launch_accumulate_pair<scalar_t, uint32_t, int64_t>(
          self, value, index, pairs, half_width, blocks);
    } else {
      launch_accumulate_pair<scalar_t, uint64_t, int64_t>(
          self, value, index, pairs, half_width, blocks);
    }
  }
}

template <typename offset_t, typename index_t>
static void launch_copy(
    void* self,
    const void* value,
    const void* index,
    int64_t chunks,
    int64_t chunks_per_row,
    int64_t self_row_chunks,
    int64_t self_rows,
    int blocks,
    c10::DeviceIndex device) {
  const auto stream = at::cuda::getCurrentCUDAStream(device);
  index_put_copy_kernel<offset_t, index_t>
      <<<blocks, kIndexPutThreads, 0, stream>>>(
          reinterpret_cast<uint4*>(self),
          reinterpret_cast<const uint4*>(value),
          static_cast<const index_t*>(index),
          static_cast<offset_t>(chunks),
          static_cast<offset_t>(chunks_per_row),
          static_cast<offset_t>(self_row_chunks),
          static_cast<offset_t>(self_rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void dispatch_copy(
    void* self,
    const void* value,
    const void* index,
    int64_t chunks,
    int64_t chunks_per_row,
    int64_t self_row_chunks,
    int64_t self_rows,
    int blocks,
    bool index_is_int,
    bool use_32bit,
    c10::DeviceIndex device) {
  if (index_is_int) {
    if (use_32bit) {
      launch_copy<uint32_t, int32_t>(
          self, value, index, chunks, chunks_per_row, self_row_chunks, self_rows, blocks, device);
    } else {
      launch_copy<uint64_t, int32_t>(
          self, value, index, chunks, chunks_per_row, self_row_chunks, self_rows, blocks, device);
    }
  } else {
    if (use_32bit) {
      launch_copy<uint32_t, int64_t>(
          self, value, index, chunks, chunks_per_row, self_row_chunks, self_rows, blocks, device);
    } else {
      launch_copy<uint64_t, int64_t>(
          self, value, index, chunks, chunks_per_row, self_row_chunks, self_rows, blocks, device);
    }
  }
}

// Hooked at the top of index_put_with_sort_kernel, after the native shape
// checks and before makeLinearIndex/sort. Only accumulate=true is handled;
// everything else must fall back to the native sort-based implementation.
bool try_launch_index_put_accum_opt(
    Tensor& self,
    const at::List<std::optional<Tensor>>& indices,
    const Tensor& value,
    bool accumulate,
    bool unsafe) {
  if (!accumulate || !index_put_opt_enabled() ||
      !index_put_opt_device_ok(self.get_device())) {
    return false;
  }
  if (indices.size() != 1 || !indices[0].has_value()) {
    return false;
  }
  // Copy the handle: List<optional<Tensor>>::operator[] returns a temporary
  // optional, so binding a reference to its contents would dangle.
  const Tensor index = *indices[0];
  if (self.device().type() != at::kCUDA ||
      value.device() != self.device() || index.device() != self.device()) {
    return false;
  }
  if (self.layout() != at::kStrided || value.layout() != at::kStrided ||
      index.layout() != at::kStrided) {
    return false;
  }
  if (self.scalar_type() != at::kHalf && self.scalar_type() != at::kBFloat16) {
    return false;
  }
  const bool index_supported =
      index.scalar_type() == at::kLong || index.scalar_type() == at::kInt;
  if (!index_supported || index.dim() != 1 || index.numel() == 0 ||
      !index.is_contiguous()) {
    return false;
  }
  if (self.dim() < 1 || self.numel() == 0 || value.numel() == 0 ||
      !self.is_contiguous() || !value.is_contiguous() ||
      value.scalar_type() != self.scalar_type() ||
      value.dim() != self.dim() || value.size(0) != index.numel()) {
    return false;
  }
  for (int64_t d = 1; d < self.dim(); ++d) {
    if (value.size(d) != self.size(d)) {
      return false;
    }
  }
  if (has_internal_overlap(self) != MemOverlap::No) {
    return false;
  }
  if (self.storage().is_alias_of(value.storage()) ||
      self.storage().is_alias_of(index.storage())) {
    return false;
  }
  // The native sort-based path is the deterministic fallback; keep it when
  // determinism is requested (including warn-only mode).
  if (globalContext().deterministicAlgorithms() ||
      globalContext().deterministicAlgorithmsWarnOnly()) {
    return false;
  }
  const int64_t self_rows = self.size(0);
  // High duplicate factor (index rows >> self rows) makes pair-atomic
  // contention lose to the native sort + warp-sequential path; measured
  // regressions at factor 6-8 (speedup 0.26-0.36) vs >=1.6x near factor 1.
  if (index.numel() > 2 * self_rows) {
    return false;
  }
  const int64_t row_elems = self.numel() / self_rows;
  const int64_t row_bytes = row_elems * self.element_size();
  if (row_elems % 2 != 0 || row_bytes % sizeof(uint32_t) != 0) {
    return false;
  }
  // Narrow rows (<= warp size) take native's small-stride kernel, which sums
  // all duplicate contributions in fp32 and rounds once; pair atomics round
  // per duplicate and would diverge bitwise. Keep narrow rows on native.
  if (row_elems <= at::cuda::warp_size()) {
    return false;
  }
  const bool aligned =
      reinterpret_cast<std::uintptr_t>(self.const_data_ptr()) % sizeof(uint32_t) == 0 &&
      reinterpret_cast<std::uintptr_t>(value.const_data_ptr()) % sizeof(uint32_t) == 0;
  if (!aligned) {
    return false;
  }
  // Duplicate destination rows make the pair atomics' summation order
  // scheduling-dependent, while native accumulate reduces each row in sorted
  // order and stays bitwise reproducible. Screen duplicates out (O(n) device
  // pass + one flag sync) and keep the deterministic native sort path for them.
  // The screen is O(n) in the index, so it is applied to every eligible call
  // including sparse scatters; no density gate is used here.
  if (index_put_accumulate_has_duplicates(
          index.const_data_ptr(), index.numel(), self_rows,
          index.scalar_type() == at::kInt, index_put_blocks(index.numel()),
          self.get_device())) {
    return false;
  }
  if (!unsafe) {
    // Match native wrapIndexOnce: async device assert on [-self_rows, self_rows),
    // no host sync; negative indices are wrapped inside the kernel.
    at::_assert_async(at::lt(index.max(), self_rows));
    at::_assert_async(at::ge(index.min(), -self_rows));
  }
  const bool use_32bit = canUse32BitIndexMath(self) &&
      canUse32BitIndexMath(value) && canUse32BitIndexMath(index);
  const int64_t pairs = value.numel() / 2;
  const int blocks = index_put_blocks(pairs);
  AT_DISPATCH_REDUCED_FLOATING_TYPES(
      self.scalar_type(), "ppu_index_put_accumulate_pair", [&] {
        dispatch_accumulate<scalar_t>(
            self, value, index, pairs, row_elems / 2, blocks, use_32bit);
      });
  return true;
}

// Hooked at the top of index_put_kernel (non-accumulate iterator path).
// Eligibility is derived from the iterator: one 1D row index expanded over
// contiguous, 16B-aligned rows of self and value.
bool try_launch_index_put_copy_iter(
    TensorIterator& iter,
    IntArrayRef index_size,
    IntArrayRef index_stride) {
  if (!index_put_opt_enabled() ||
      !index_put_opt_device_ok(iter.device().index())) {
    return false;
  }
  if (iter.device_type() != at::kCUDA || iter.ntensors() != 3 ||
      iter.ndim() != 2 || index_size.size() != 1) {
    return false;
  }
  if (globalContext().deterministicAlgorithms() ||
      globalContext().deterministicAlgorithmsWarnOnly()) {
    return false;
  }
  const auto index_dtype = iter.dtype(2);
  if (index_dtype != at::kLong && index_dtype != at::kInt) {
    return false;
  }
  const int64_t elem = iter.element_size(0);
  if (elem != iter.element_size(1) || elem <= 0) {
    return false;
  }
  const int64_t row_elems = iter.shape()[0];
  const int64_t rows = iter.shape()[1];
  if (row_elems <= 0 || rows <= 0) {
    return false;
  }
  const int64_t row_bytes = row_elems * elem;
  if (row_bytes % sizeof(uint4) != 0) {
    return false;
  }
  // Fastest-moving-first iterator layout: dim0 = row elements, dim1 = rows.
  // restride_src zeroes self's indexed-dim stride in the iterator and moves
  // the real self row stride (bytes) into index_stride[0].
  const int64_t self_row_stride = index_stride[0];
  if (iter.strides(0)[0] != elem ||
      iter.strides(1)[0] != elem || iter.strides(1)[1] != row_bytes ||
      iter.strides(2)[0] != 0 ||
      iter.strides(2)[1] != static_cast<int64_t>(iter.element_size(2)) ||
      self_row_stride % sizeof(uint4) != 0 ||
      self_row_stride < row_bytes) {
    return false;
  }
  const bool aligned =
      reinterpret_cast<std::uintptr_t>(iter.data_ptr(0)) % sizeof(uint4) == 0 &&
      reinterpret_cast<std::uintptr_t>(iter.data_ptr(1)) % sizeof(uint4) == 0;
  if (!aligned) {
    return false;
  }
  const int64_t self_rows = index_size[0];
  // Sparse updates: the duplicate screen zeroes 4B per destination row, so a
  // tiny update into a huge tensor would memset a huge scratch buffer. Leave
  // sparse scatters to the native iterator path.
  if (self_rows > 8 * rows) {
    return false;
  }
  // Duplicate indices make the native iterator path a scheduling-dependent
  // race whose winner this kernel's thread mapping cannot reproduce; screen
  // them out (O(n) device pass + one flag sync) and fall back to native.
  if (index_put_copy_has_duplicates(
          iter.data_ptr(2), rows, self_rows, index_dtype == at::kInt,
          index_put_blocks(rows), iter.device().index())) {
    return false;
  }
  const int64_t chunks_per_row = row_bytes / sizeof(uint4);
  const int64_t self_row_chunks = self_row_stride / sizeof(uint4);
  const int64_t chunks = rows * chunks_per_row;
  // Offsets are relative to the iterator data pointers, so numel-based bounds
  // are sufficient for 32-bit addressing regardless of storage offsets.
  const bool use_32bit =
      self_rows * self_row_stride <= std::numeric_limits<int32_t>::max() &&
      chunks * static_cast<int64_t>(sizeof(uint4)) <=
          std::numeric_limits<int32_t>::max() &&
      rows * iter.element_size(2) <= std::numeric_limits<int32_t>::max();
  const int blocks = index_put_blocks(chunks);
  dispatch_copy(
      iter.data_ptr(0), iter.data_ptr(1), iter.data_ptr(2), chunks,
      chunks_per_row, self_row_chunks, self_rows, blocks, index_dtype == at::kInt, use_32bit,
      iter.device().index());
  return true;
}

// Sorted-path fast path: replaces indexing_backward_kernel after the native
// cub radix sort (which is kept, it is cheap and gives the deterministic order).
// One block per destination row; the whole block cooperates on the feature
// dimension with 16B vector accesses. The weight row is loaded once and kept
// in registers across the duplicate loop, so grad_weight traffic drops from
// one read+write per duplicate to a single read+write.
// Bitwise-identical to native: duplicates are processed in sorted order
// (= ascending source row), each step accumulates in fp32 and rounds back to
// bf16/fp16 exactly like indexing_backward_kernel's per-duplicate store.
template <typename scalar_t>
__global__ void index_put_sorted_accum_kernel(
    scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ value,
    const int64_t* __restrict__ sorted_indices,
    const int64_t* __restrict__ orig_indices,
    int64_t numel,
    int64_t slice,
    int64_t self_rows,
    bool accumulate) {
  using vec_t = uint4; // 8 x bf16/fp16
  constexpr int kVecElems = sizeof(vec_t) / sizeof(scalar_t);
  __shared__ int64_t sh_start;
  __shared__ int64_t sh_end;
  const int64_t row = blockIdx.x;
  if (threadIdx.x == 0) {
    // First sorted position with sorted_indices >= row (groups are contiguous).
    int64_t lo = 0, hi = numel;
    while (lo < hi) {
      const int64_t mid = (lo + hi) / 2;
      if (sorted_indices[mid] < row) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    int64_t end = lo;
    while (end < numel && sorted_indices[end] == row) {
      ++end;
    }
    sh_start = lo;
    sh_end = end;
  }
  __syncthreads();
  const int64_t start = sh_start;
  const int64_t end = sh_end;
  if (start == end) {
    return; // destination row untouched
  }
  const int64_t chunks = slice / kVecElems;
  vec_t* w_row = reinterpret_cast<vec_t*>(weight + row * slice);
  if (!accumulate) {
    // Native keeps only the last duplicate: pure row copy, no arithmetic.
    const vec_t* v_row = reinterpret_cast<const vec_t*>(
        value + orig_indices[end - 1] * slice);
    for (int64_t c = threadIdx.x; c < chunks; c += blockDim.x) {
      w_row[c] = v_row[c];
    }
    return;
  }
  for (int64_t c = threadIdx.x; c < chunks; c += blockDim.x) {
    vec_t wv = w_row[c];
    scalar_t* w_elems = reinterpret_cast<scalar_t*>(&wv);
    for (int64_t k = start; k < end; ++k) {
      const vec_t gv = reinterpret_cast<const vec_t*>(
          value + orig_indices[k] * slice)[c];
      const scalar_t* g_elems = reinterpret_cast<const scalar_t*>(&gv);
#pragma unroll
      for (int e = 0; e < kVecElems; ++e) {
        // Same opmath (fp32) accumulate + per-duplicate rounding as native.
        const float acc = static_cast<float>(w_elems[e]) +
            static_cast<float>(g_elems[e]);
        w_elems[e] = static_cast<scalar_t>(acc);
      }
    }
    w_row[c] = wv;
  }
}

static void dispatch_sorted_accum(
    void* weight,
    const void* value,
    const int64_t* sorted_indices,
    const int64_t* orig_indices,
    int64_t numel,
    int64_t slice,
    int64_t self_rows,
    bool accumulate,
    at::ScalarType dtype,
    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(self_rows));
  const dim3 block(kIndexPutThreads);
  if (dtype == at::kBFloat16) {
    index_put_sorted_accum_kernel<at::BFloat16><<<grid, block, 0, stream>>>(
        static_cast<at::BFloat16*>(weight),
        static_cast<const at::BFloat16*>(value),
        sorted_indices, orig_indices, numel, slice, self_rows, accumulate);
  } else {
    index_put_sorted_accum_kernel<at::Half><<<grid, block, 0, stream>>>(
        static_cast<at::Half*>(weight),
        static_cast<const at::Half*>(value),
        sorted_indices, orig_indices, numel, slice, self_rows, accumulate);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool try_launch_index_put_sorted_opt(
    const Tensor& sorted_indices,
    const Tensor& orig_indices,
    const Tensor& value,
    Tensor& self,
    const Tensor& orig_self,
    int64_t num_indices,
    int64_t sliceSize,
    int64_t nElemBefore,
    bool accumulate) {
  if (!index_put_opt_enabled()) {
    return false;
  }
  // Single outer element, contiguous bf16/fp16 rows whose width is a whole
  // number of 16B vectors; everything else falls back to the native kernel.
  // self must be the caller's original tensor: when makeLinearIndex produced
  // a contiguous/permuted copy, the native path still owes a copy-back that an
  // early return here would skip.
  if (nElemBefore != 1 || num_indices <= 0 || sliceSize <= 0 ||
      sliceSize % 8 != 0 || self.dim() != 2 ||
      !self.is_same(orig_self) ||
      (value.scalar_type() != at::kBFloat16 &&
       value.scalar_type() != at::kHalf) ||
      !self.is_contiguous() || !value.is_contiguous() ||
      !sorted_indices.is_contiguous() || !orig_indices.is_contiguous() ||
      sorted_indices.scalar_type() != at::kLong ||
      orig_indices.scalar_type() != at::kLong ||
      !index_put_opt_device_ok(self.get_device())) {
    return false;
  }
  // _index_put_impl_ does not require matching dtypes upstream; native fails
  // cleanly in data_ptr<scalar_t>(), while this hook reinterprets pointers,
  // so require an exact match here.
  if (self.scalar_type() != value.scalar_type()) {
    return false;
  }
  // Narrow rows (<= warp size) take native's small-stride kernel, which sums
  // all duplicates in fp32 and rounds once; our per-duplicate rounding would
  // diverge bitwise. Keep narrow rows on native.
  if (sliceSize <= at::cuda::warp_size()) {
    return false;
  }
  const int64_t self_rows = self.size(0);
  // Block-per-row grid scales with self_rows: for sparse scatters
  // (self_rows > num_indices, average duplicates < 1) most blocks would
  // binary-search and exit idle while the native grid scales with
  // num_indices; leave those to native.
  if (self_rows > num_indices) {
    return false;
  }
  // One block per destination row: stay within the device grid-x limit.
  if (self_rows >
      at::cuda::getDeviceProperties(self.get_device())->maxGridSize[0]) {
    return false;
  }
  if (self_rows <= 0 ||
      reinterpret_cast<std::uintptr_t>(self.data_ptr()) % sizeof(uint4) != 0 ||
      reinterpret_cast<std::uintptr_t>(value.data_ptr()) % sizeof(uint4) != 0) {
    return false;
  }
  dispatch_sorted_accum(
      self.data_ptr(), value.const_data_ptr(),
      sorted_indices.const_data_ptr<int64_t>(),
      orig_indices.const_data_ptr<int64_t>(),
      num_indices, sliceSize, self_rows, accumulate,
      value.scalar_type(), at::cuda::getCurrentCUDAStream());
  return true;
}

} // namespace at::native::ppu_index_put_opt

#endif