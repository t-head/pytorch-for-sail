# Owner(s): ["module: ppu"]
"""Correctness and admission tests for ppu_opt_index_put_kernels.

Fast paths under test (PR flytiger-eco/pytorch-for-sail#142 module pattern):
  - _index_put_impl_ accumulate=True : sort-free paired fp16/bf16 atomicAdd
  - _index_put_impl_ accumulate=False: vectorized 16B row-copy

Run: pytest test/ppu_tests/test_index_put.py -v
"""
import os
import subprocess
import sys
import unittest

import torch
from torch.testing._internal.common_utils import TestCase, run_tests


OPT_ACCUM_KERNEL = "index_put_accumulate_pair_kernel"
OPT_COPY_KERNEL = "index_put_copy_kernel"
OPT_SORTED_KERNEL = "index_put_sorted_accum_kernel"
NATIVE_ACCUM_KERNEL = "indexing_backward_kernel"
NATIVE_PUT_KERNEL = "index_elementwise_kernel"


def _is_ppu_sm89():
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major, minor) == (8, 9)


def _kernel_names(fn, iters=3):
    from torch.profiler import profile, ProfilerActivity
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    return [ka.key for ka in prof.key_averages() if ka.device_time_total > 0]


@unittest.skipUnless(_is_ppu_sm89(), "requires PPU sm89 (M890)")
class TestIndexPutOpt(TestCase):
    def setUp(self):
        self.device = "cuda:0"
        torch.manual_seed(20261214)

    # ---------- accumulate=True: paired atomics ----------
    def _check_accum(self, dtype, self_shape, n_idx, idx_kind, index_dtype=torch.long,
                     expect_opt=True):
        rows = self_shape[0]
        base = torch.randn(self_shape, device=self.device, dtype=torch.float32)
        values = torch.randn((n_idx,) + tuple(self_shape[1:]),
                             device=self.device, dtype=torch.float32)
        if idx_kind == "perm":
            idx = torch.randperm(rows, device=self.device)[:n_idx]
        elif idx_kind == "dup":  # MoE top-k style duplicates
            idx = torch.randint(0, rows, (n_idx,), device=self.device)
        else:  # full coverage permutation
            idx = torch.randperm(rows, device=self.device)
        idx = idx.to(index_dtype)
        # fp32 reference (order-independent up to fp32 rounding)
        ref = base.clone()
        ref.index_put_((idx.long(),), values, accumulate=True)
        got = base.to(dtype).clone()
        got.index_put_((idx,), values.to(dtype), accumulate=True)
        # 命中检查用独立副本，避免多次 accumulate 污染被测结果
        probe = base.to(dtype).clone()
        names = _kernel_names(
            lambda: probe.index_put_((idx,), values.to(dtype), accumulate=True))
        if expect_opt:
            self.assertTrue(any(OPT_ACCUM_KERNEL in n for n in names), names)
        else:
            self.assertFalse(any(OPT_ACCUM_KERNEL in n for n in names), names)
            # 原子路径回落后，sort 路径可能命中逐位等价的 sorted 优化 kernel
            self.assertTrue(any(NATIVE_ACCUM_KERNEL in n or OPT_SORTED_KERNEL in n
                                for n in names), names)
        # bf16/fp16 atomic accumulation order differs from the fp32 reference;
        # bound the error by dtype eps * sqrt(k) growth instead of exact match.
        tol = {torch.bfloat16: (2e-1, 2e-2), torch.float16: (5e-2, 5e-3)}[dtype]
        self.assertEqual(got.float(), ref, atol=tol[0], rtol=tol[1])

    def test_accum_bf16_perm(self):
        self._check_accum(torch.bfloat16, (4096, 2048), 4096, "full")

    def test_accum_bf16_topk_dup(self):
        # 重复度 6 > 2：原子竞争不敌 native sort 路径，应回落且数值仍正确
        self._check_accum(torch.bfloat16, (4096, 2048), 24576, "dup", expect_opt=False)

    def test_accum_fp16_dup(self):
        self._check_accum(torch.float16, (2048, 1024), 8192, "dup", expect_opt=False)

    def test_accum_bf16_low_dup(self):
        # 重复度 1.5 <= 2：成对原子加命中
        self._check_accum(torch.bfloat16, (4096, 2048), 6144, "dup")

    def test_accum_int32_index(self):
        self._check_accum(torch.bfloat16, (1024, 512), 4096, "dup", expect_opt=False)
        self._check_accum(torch.bfloat16, (4096, 512), 4096, "dup",
                          index_dtype=torch.int32)

    def test_accum_3d(self):
        self._check_accum(torch.bfloat16, (256, 32, 64), 1024, "dup", expect_opt=False)
        self._check_accum(torch.bfloat16, (1024, 32, 64), 1024, "dup")

    def test_accum_unsafe_false_range_check(self):
        # native wrapIndexOnce 用异步 device assert（RuntimeError）且会污染
        # CUDA context，故在子进程验证；优化路径与 native 行为一致
        code = (
            "import torch\n"
            "b=torch.zeros(64,128,device='cuda',dtype=torch.bfloat16)\n"
            "i=torch.tensor([0,64],device='cuda')\n"
            "v=torch.ones(2,128,device='cuda',dtype=torch.bfloat16)\n"
            "try:\n"
            "    b.index_put_((i,),v,accumulate=True)\n"
            "    torch.cuda.synchronize()\n"
            "    raise SystemExit('NO_ERROR')\n"
            "except RuntimeError as e:\n"
            "    assert 'assert' in str(e).lower(), str(e)\n"
            "    print('RANGE_OK')\n"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd="/tmp",
                             capture_output=True, text=True, timeout=600)
        self.assertIn("RANGE_OK", out.stdout, out.stderr[-2000:])

    def test_accum_negative_index(self):
        # native sort 路径 remainder 回绕负索引，优化路径必须一致；
        # 无重复行，用 fp32 手工回绕累加作独立参考（逐位一致）
        base = torch.randn(512, 256, device=self.device, dtype=torch.bfloat16)
        idx = torch.tensor([-1, -512, 3], device=self.device)
        val = torch.randn(3, 256, device=self.device, dtype=torch.bfloat16)
        ref = base.float()
        for j, i in enumerate(idx.tolist()):
            ref[i % 512] += val[j].float()
        got = base.clone()
        got.index_put_((idx,), val, accumulate=True)
        # bf16 原子累加 vs fp32 参考存在 dtype 舍入差，按容差比对
        self.assertEqual(got.float(), ref, atol=2e-2, rtol=2e-2)
        probe = base.clone()
        names = _kernel_names(lambda: probe.index_put_((idx,), val, accumulate=True))
        self.assertTrue(any(OPT_ACCUM_KERNEL in n for n in names), names)

    def test_accum_negative_index_unsafe(self):
        # unsafe 负索引：native 本身不回绕（ON/OFF 行为一致），
        # 用 DISABLE 子进程取 native 结果做逐位对照
        code = (
            "import torch\n"
            "torch.manual_seed(20261214)\n"
            "b=torch.randn(512,256,device='cuda',dtype=torch.bfloat16)\n"
            "i=torch.tensor([-1,7],device='cuda')\n"
            "v=torch.randn(2,256,device='cuda',dtype=torch.bfloat16)\n"
            "torch._unsafe_index_put(b,(i,),v,True)\n"
            "torch.save(b.cpu(),'/tmp/ppu_neg_unsafe_ref.pt')\n"
        )
        env = dict(os.environ, PYTORCH_DISABLE_PPU_INDEX_PUT_OPT="1")
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd="/tmp",
                             capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        ref = torch.load("/tmp/ppu_neg_unsafe_ref.pt").to(self.device)
        torch.manual_seed(20261214)
        base = torch.randn(512, 256, device=self.device, dtype=torch.bfloat16)
        idx = torch.tensor([-1, 7], device=self.device)
        val = torch.randn(2, 256, device=self.device, dtype=torch.bfloat16)
        got = base.clone()
        torch._unsafe_index_put(got, (idx,), val, True)
        self.assertEqual(got, ref, atol=0, rtol=0)

    # ---------- accumulate=False: vectorized row copy ----------
    def _check_copy(self, dtype, self_shape, n_idx, index_dtype=torch.long):
        rows, inner = self_shape
        if dtype in (torch.int64, torch.int32):
            base = torch.randint(-1000, 1000, self_shape, device=self.device, dtype=dtype)
            values = torch.randint(-1000, 1000, (n_idx, inner), device=self.device, dtype=dtype)
        else:
            base = torch.randn(self_shape, device=self.device, dtype=dtype)
            values = torch.randn(n_idx, inner, device=self.device, dtype=dtype)
        idx = torch.randperm(rows, device=self.device)[:n_idx].to(index_dtype)
        got = base.clone()
        got.index_put_((idx,), values)
        ref = base.clone()
        ref.index_put_((idx.long(),), values)
        self.assertEqual(got, ref, atol=0, rtol=0)
        probe = base.clone()
        names = _kernel_names(lambda: probe.index_put_((idx,), values))
        self.assertTrue(any(OPT_COPY_KERNEL in n for n in names), names)

    def test_copy_bf16(self):
        self._check_copy(torch.bfloat16, (4096, 2048), 3072)

    def test_copy_fp32(self):
        self._check_copy(torch.float32, (2048, 1024), 2048)

    def test_copy_int64(self):
        self._check_copy(torch.int64, (1024, 256), 512)

    def test_copy_int32_index(self):
        self._check_copy(torch.bfloat16, (1024, 512), 777,
                         index_dtype=torch.int32)

    def test_copy_duplicate_rows_one_wins(self):
        rows, inner = 512, 256
        base = torch.randn(rows, inner, device=self.device, dtype=torch.bfloat16)
        idx = torch.randint(0, rows, (2048,), device=self.device)
        values = torch.randn(2048, inner, device=self.device, dtype=torch.bfloat16)
        got = base.clone()
        got.index_put_((idx,), values)
        # 重复索引下 native 与优化路径都不保证整行来自同一 source：
        # 逐元素必须等于某个候选 source 行的对应元素
        for dst in idx.unique().tolist():
            cand = values[idx == dst]
            ok = (cand == got[dst]).any(dim=0).all()
            self.assertTrue(ok, f"dst row {dst} has element from no source row")

    def test_copy_64bit_addressing(self):
        # self bytes > INT32_MAX forces the 64-bit offset path
        rows, inner = 65536, 16384  # 2 GiB bf16
        base = torch.zeros(rows, inner, device=self.device, dtype=torch.bfloat16)
        idx = torch.arange(0, rows, 8, device=self.device)
        values = torch.ones(idx.numel(), inner, device=self.device, dtype=torch.bfloat16)
        base.index_put_((idx,), values)
        self.assertTrue((base[::8] == 1).all())
        self.assertTrue((base[1::8] == 0).all())

    # ---------- admission misses must fall back to native ----------
    def _assert_native_accum(self, make_call):
        call = make_call()
        names = _kernel_names(call)
        self.assertFalse(any(OPT_ACCUM_KERNEL in n for n in names), names)
        self.assertTrue(any(NATIVE_ACCUM_KERNEL in n or OPT_SORTED_KERNEL in n
                            for n in names), names)

    def test_miss_noncontig_self(self):
        base = torch.randn(512, 512, device=self.device, dtype=torch.bfloat16)[:, ::2]
        idx = torch.arange(256, device=self.device)
        val = torch.randn(256, 256, device=self.device, dtype=torch.bfloat16)
        self._assert_native_accum(lambda: lambda: base.index_put_((idx,), val, accumulate=True))

    def test_miss_odd_inner(self):
        base = torch.randn(512, 257, device=self.device, dtype=torch.bfloat16)
        idx = torch.arange(256, device=self.device)
        val = torch.randn(256, 257, device=self.device, dtype=torch.bfloat16)
        self._assert_native_accum(lambda: lambda: base.index_put_((idx,), val, accumulate=True))

    def test_miss_fp32_accum(self):
        base = torch.randn(512, 256, device=self.device, dtype=torch.float32)
        idx = torch.arange(256, device=self.device)
        val = torch.randn(256, 256, device=self.device, dtype=torch.float32)
        self._assert_native_accum(lambda: lambda: base.index_put_((idx,), val, accumulate=True))

    def test_miss_2d_index(self):
        base = torch.randn(512, 256, device=self.device, dtype=torch.bfloat16)
        idx = torch.arange(256, device=self.device).reshape(16, 16)
        val = torch.randn(16, 16, 256, device=self.device, dtype=torch.bfloat16)
        self._assert_native_accum(lambda: lambda: base.index_put_((idx,), val, accumulate=True))

    def test_miss_broadcast_value(self):
        # broadcast value 展开后 contiguous，sort 路径的 sorted 优化可命中
        base = torch.randn(512, 256, device=self.device, dtype=torch.bfloat16)
        idx = torch.arange(256, device=self.device)
        val = torch.randn(1, 256, device=self.device, dtype=torch.bfloat16)
        names = _kernel_names(lambda: base.index_put_((idx,), val, accumulate=True))
        self.assertFalse(any(OPT_ACCUM_KERNEL in n for n in names), names)
        self.assertTrue(any(OPT_SORTED_KERNEL in n for n in names), names)

    def test_sorted_deterministic_bitwise(self):
        # 确定性模式下 sorted 优化命中，且与 native（DISABLE 子进程）逐位一致、双跑可复现
        code = (
            "import torch\n"
            "torch.manual_seed(7)\n"
            "b=torch.randn(512,256,device='cuda',dtype=torch.bfloat16)\n"
            "i=torch.randint(0,512,(2048,),device='cuda')\n"
            "v=torch.randn(2048,256,device='cuda',dtype=torch.bfloat16)\n"
            "torch.use_deterministic_algorithms(True)\n"
            "o=b.clone();o.index_put_((i,),v,accumulate=True)\n"
            "torch.save(o.cpu(),'/tmp/ppu_sorted_det_ref.pt')\n"
            "print('REF_OK')\n"
        )
        env = dict(os.environ, PYTORCH_DISABLE_PPU_INDEX_PUT_OPT="1")
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd="/tmp",
                             capture_output=True, text=True, timeout=600)
        self.assertIn("REF_OK", out.stdout, out.stderr[-2000:])
        ref = torch.load("/tmp/ppu_sorted_det_ref.pt", weights_only=True).to(self.device)
        torch.manual_seed(7)
        base = torch.randn(512, 256, device=self.device, dtype=torch.bfloat16)
        idx = torch.randint(0, 512, (2048,), device=self.device)
        val = torch.randn(2048, 256, device=self.device, dtype=torch.bfloat16)
        torch.use_deterministic_algorithms(True)
        try:
            got = base.clone()
            got.index_put_((idx,), val, accumulate=True)
            self.assertEqual(got, ref, atol=0, rtol=0)
            again = base.clone()
            again.index_put_((idx,), val, accumulate=True)
            self.assertEqual(got, again, atol=0, rtol=0)
            probe = base.clone()
            names = _kernel_names(
                lambda: probe.index_put_((idx,), val, accumulate=True))
            self.assertTrue(any(OPT_SORTED_KERNEL in n for n in names), names)
        finally:
            torch.use_deterministic_algorithms(False)

    def test_miss_copy_noncontig_value(self):
        # 非连续 value 使 copy 快路径回落；非累积 + 非确定性走 iterator 路径
        base = torch.randn(512, 256, device=self.device, dtype=torch.bfloat16)
        idx = torch.arange(256, device=self.device)
        val = torch.randn(256, 512, device=self.device, dtype=torch.bfloat16)[:, ::2]
        names = _kernel_names(lambda: base.index_put_((idx,), val))
        self.assertFalse(any(OPT_COPY_KERNEL in n for n in names), names)
        self.assertTrue(any(NATIVE_PUT_KERNEL in n for n in names), names)

    def test_copy_negative_index(self):
        base = torch.randn(512, 256, device=self.device, dtype=torch.bfloat16)
        idx = torch.tensor([-1, -512, 5], device=self.device)
        val = torch.randn(3, 256, device=self.device, dtype=torch.bfloat16)
        got = base.clone()
        got.index_put_((idx,), val)
        ref = base.clone()
        ref[idx] = val
        self.assertEqual(got, ref, atol=0, rtol=0)
        probe = base.clone()
        names = _kernel_names(lambda: probe.index_put_((idx,), val))
        self.assertTrue(any(OPT_COPY_KERNEL in n for n in names), names)

    def test_sorted_copy_deterministic(self):
        # 确定性非累积走 sort 路径，sorted 优化命中（last-duplicate-wins 纯拷贝）
        base = torch.randn(512, 256, device=self.device, dtype=torch.bfloat16)
        idx = torch.randint(0, 512, (2048,), device=self.device)
        val = torch.randn(2048, 256, device=self.device, dtype=torch.bfloat16)
        torch.use_deterministic_algorithms(True)
        try:
            got = base.clone()
            got.index_put_((idx,), val)
            ref = base.clone()
            for r in range(idx.numel()):
                ref[idx[r]] = val[r]
            self.assertEqual(got, ref, atol=0, rtol=0)
            probe = base.clone()
            names = _kernel_names(lambda: probe.index_put_((idx,), val))
            self.assertFalse(any(OPT_COPY_KERNEL in n for n in names), names)
            self.assertTrue(any(OPT_SORTED_KERNEL in n for n in names), names)
        finally:
            torch.use_deterministic_algorithms(False)

    def test_sorted_accum_real_shape_bitwise(self):
        # 真实训练形态 [8192,2048]<-[65536,2048] dup=8：与 native 逐位一致
        code = (
            "import torch\n"
            "torch.manual_seed(42)\n"
            "b=torch.randn(8192,2048,device='cuda',dtype=torch.bfloat16)\n"
            "i=torch.arange(8192,device='cuda').repeat_interleave(8)\n"
            "i=i[torch.randperm(65536,device='cuda')]\n"
            "v=torch.randn(65536,2048,device='cuda',dtype=torch.bfloat16)\n"
            "o=b.clone();o.index_put_((i,),v,accumulate=True)\n"
            "torch.save(o.cpu(),'/tmp/ppu_sorted_real_ref.pt')\n"
            "print('REF_OK')\n"
        )
        env = dict(os.environ, PYTORCH_DISABLE_PPU_INDEX_PUT_OPT="1")
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd="/tmp",
                             capture_output=True, text=True, timeout=600)
        self.assertIn("REF_OK", out.stdout, out.stderr[-2000:])
        ref = torch.load("/tmp/ppu_sorted_real_ref.pt", weights_only=True).to(self.device)
        torch.manual_seed(42)
        base = torch.randn(8192, 2048, device=self.device, dtype=torch.bfloat16)
        idx = torch.arange(8192, device=self.device).repeat_interleave(8)
        idx = idx[torch.randperm(65536, device=self.device)]
        val = torch.randn(65536, 2048, device=self.device, dtype=torch.bfloat16)
        got = base.clone()
        got.index_put_((idx,), val, accumulate=True)
        self.assertEqual(got, ref, atol=0, rtol=0)
        probe = base.clone()
        names = _kernel_names(
            lambda: probe.index_put_((idx,), val, accumulate=True))
        self.assertTrue(any(OPT_SORTED_KERNEL in n for n in names), names)

    def test_sorted_accum_fp16_bitwise(self):
        code = (
            "import torch\n"
            "torch.manual_seed(3)\n"
            "b=torch.randn(1024,512,device='cuda',dtype=torch.float16)\n"
            "i=torch.randint(0,1024,(4096,),device='cuda')\n"
            "v=torch.randn(4096,512,device='cuda',dtype=torch.float16)\n"
            "o=b.clone();o.index_put_((i,),v,accumulate=True)\n"
            "torch.save(o.cpu(),'/tmp/ppu_sorted_fp16_ref.pt')\n"
            "print('REF_OK')\n"
        )
        env = dict(os.environ, PYTORCH_DISABLE_PPU_INDEX_PUT_OPT="1")
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd="/tmp",
                             capture_output=True, text=True, timeout=600)
        self.assertIn("REF_OK", out.stdout, out.stderr[-2000:])
        ref = torch.load("/tmp/ppu_sorted_fp16_ref.pt", weights_only=True).to(self.device)
        torch.manual_seed(3)
        base = torch.randn(1024, 512, device=self.device, dtype=torch.float16)
        idx = torch.randint(0, 1024, (4096,), device=self.device)
        val = torch.randn(4096, 512, device=self.device, dtype=torch.float16)
        got = base.clone()
        got.index_put_((idx,), val, accumulate=True)
        self.assertEqual(got, ref, atol=0, rtol=0)

    def test_disable_env_switch(self):
        code = (
            "import torch;"
            "from torch.profiler import profile, ProfilerActivity;"
            "b=torch.randn(512,256,device='cuda',dtype=torch.bfloat16);"
            "i=torch.arange(256,device='cuda');v=torch.randn(256,256,device='cuda',dtype=torch.bfloat16);"
            "f=lambda: b.index_put_((i,),v,accumulate=True);"
            "f();torch.cuda.synchronize();"
            "p=profile(activities=[ProfilerActivity.CUDA]);p.start();"
            "[f() for _ in range(3)];torch.cuda.synchronize();p.stop();"
            "ns=[k.key for k in p.key_averages() if k.device_time_total>0];"
            "assert any('indexing_backward_kernel' in n for n in ns), ns;"
            "assert not any('index_put_accumulate_pair_kernel' in n for n in ns), ns;"
            "print('DISABLE_OK')"
        )
        env = dict(os.environ, PYTORCH_DISABLE_PPU_INDEX_PUT_OPT="1")
        # cwd 不能是源码树，否则 import torch 会命中源码目录而非已安装 wheel
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd="/tmp",
                             capture_output=True, text=True, timeout=600)
        self.assertIn("DISABLE_OK", out.stdout, out.stderr[-2000:])


if __name__ == "__main__":
    run_tests()