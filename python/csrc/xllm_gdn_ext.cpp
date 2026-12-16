#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <acl/acl.h>
#include "aclnnop/aclnn_mega_gdn_mtp_decode.h"
#include "aclnnop/aclnn_mega_gdn_prefill_op.h"

#include <dlfcn.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

using Tensor = at::Tensor;
using Ptr = void *;
using CreateTensorFn = aclTensor *(*)(
    const int64_t *, uint64_t, aclDataType, const int64_t *, int64_t,
    aclFormat, const int64_t *, uint64_t, void *);
using DestroyTensorFn = int (*)(const aclTensor *);
using FftsFn = int (*)(uint64_t *, uint32_t *);

struct Runtime {
  std::vector<Ptr> handles;
  CreateTensorFn create_tensor = nullptr;
  DestroyTensorFn destroy_tensor = nullptr;
  FftsFn get_ffts = nullptr;
  decltype(&aclnnMegaGdnMtpDecodeGetWorkspaceSize) decode_query = nullptr;
  decltype(&aclnnMegaGdnMtpDecode) decode_launch = nullptr;
  decltype(&aclnnMegaGdnPrefillOpGetWorkspaceSize) prefill_query = nullptr;
  decltype(&aclnnMegaGdnPrefillOp) prefill_launch = nullptr;
  int64_t cached_ffts = 0;

  Ptr resolve(void *h, const char *name) {
    Ptr p = dlsym(h, name);
    TORCH_CHECK(p != nullptr, "dlsym failed for ", name, ": ", dlerror());
    return p;
  }

  explicit Runtime(const std::string &cust_opapi_path) {
    Ptr h_cust = dlopen(cust_opapi_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(h_cust != nullptr, "dlopen ", cust_opapi_path, " failed: ", dlerror());
    handles.push_back(h_cust);

    Ptr h_opapi = dlopen("libopapi.so", RTLD_LAZY | RTLD_LOCAL);
    TORCH_CHECK(h_opapi != nullptr, "dlopen libopapi.so failed: ", dlerror());
    handles.push_back(h_opapi);

    Ptr h_rt = dlopen("libruntime.so", RTLD_LAZY | RTLD_LOCAL);
    TORCH_CHECK(h_rt != nullptr, "dlopen libruntime.so failed: ", dlerror());
    handles.push_back(h_rt);

    decode_query = reinterpret_cast<decltype(decode_query)>(
        resolve(h_cust, "aclnnMegaGdnMtpDecodeGetWorkspaceSize"));
    decode_launch = reinterpret_cast<decltype(decode_launch)>(
        resolve(h_cust, "aclnnMegaGdnMtpDecode"));
    prefill_query = reinterpret_cast<decltype(prefill_query)>(
        resolve(h_cust, "aclnnMegaGdnPrefillOpGetWorkspaceSize"));
    prefill_launch = reinterpret_cast<decltype(prefill_launch)>(
        resolve(h_cust, "aclnnMegaGdnPrefillOp"));
    create_tensor = reinterpret_cast<CreateTensorFn>(resolve(h_opapi, "aclCreateTensor"));
    destroy_tensor = reinterpret_cast<DestroyTensorFn>(resolve(h_opapi, "aclDestroyTensor"));
    get_ffts = reinterpret_cast<FftsFn>(resolve(h_rt, "rtGetC2cCtrlAddr"));
  }

  int64_t ffts_addr() {
    if (cached_ffts == 0) {
      uint64_t addr = 0;
      uint32_t len = 0;
      TORCH_CHECK(get_ffts(&addr, &len) == 0 && addr != 0, "rtGetC2cCtrlAddr failed");
      cached_ffts = static_cast<int64_t>(addr);
    }
    return cached_ffts;
  }
};

static std::unique_ptr<Runtime> g_rt;

static aclDataType to_acl_dtype(at::ScalarType t) {
  switch (t) {
    case at::kBFloat16: return ACL_BF16;
    case at::kHalf:     return ACL_FLOAT16;
    case at::kFloat:    return ACL_FLOAT;
    case at::kInt:      return ACL_INT32;
    case at::kLong:     return ACL_INT64;
    case at::kBool:     return ACL_BOOL;
    case at::kByte:     return ACL_UINT8;
    default:
      TORCH_CHECK(false, "Unsupported dtype: ", c10::toString(t));
  }
}

struct AclCtx {
  std::vector<const aclTensor *> desc;
  std::vector<Tensor> keepalive;

  ~AclCtx() {
    if (g_rt) {
      for (const aclTensor *t : desc) {
        g_rt->destroy_tensor(t);
      }
    }
  }

  const aclTensor *wrap(const Tensor &v, const at::Device &dev, const char *name) {
    TORCH_CHECK(v.defined(), "xllm_gdn_ext: tensor '", name, "' is undefined");
    TORCH_CHECK(v.device() == dev,
                "xllm_gdn_ext: tensor '", name, "' device mismatch: got ",
                v.device(), ", expected ", dev);
    TORCH_CHECK(v.is_contiguous(),
                "xllm_gdn_ext: tensor '", name,
                "' must be contiguous (got sizes=", v.sizes(),
                ", strides=", v.strides(),
                ", storage_offset=", v.storage_offset(), ")");
    const int64_t elem_sz = v.element_size();
    const int64_t stor_bytes = static_cast<int64_t>(v.storage().nbytes());
    TORCH_CHECK(elem_sz > 0 && stor_bytes >= 0 && (stor_bytes % elem_sz) == 0,
                "xllm_gdn_ext: tensor '", name,
                "' has invalid storage metadata (elem_size=", elem_sz,
                ", storage_nbytes=", stor_bytes, ")");
    const int64_t stor_elems = stor_bytes / elem_sz;
    TORCH_CHECK(v.storage_offset() >= 0 && v.storage_offset() <= stor_elems &&
                    v.numel() <= stor_elems - v.storage_offset(),
                "xllm_gdn_ext: tensor '", name,
                "' view exceeds backing storage (sizes=", v.sizes(),
                ", storage_offset=", v.storage_offset(),
                ", numel=", v.numel(),
                ", storage_elems=", stor_elems, ")");
    aclTensor *t = g_rt->create_tensor(
        v.sizes().data(), static_cast<uint64_t>(v.dim()),
        to_acl_dtype(v.scalar_type()),
        v.strides().data(), v.storage_offset(),
        ACL_FORMAT_ND, &stor_elems, 1,
        const_cast<void *>(v.storage().data()));
    TORCH_CHECK(t != nullptr, "xllm_gdn_ext: aclCreateTensor failed for '", name, "'");
    desc.push_back(t);
    keepalive.push_back(v);
    return t;
  }

  void record_all(c10_npu::NPUStream stream) const {
    for (const auto &v : keepalive) {
      c10_npu::NPUCachingAllocator::recordStream(v.storage().data_ptr(), stream);
    }
  }
};

static bool is_inner_slot_contiguous(const Tensor &bank) {
  int64_t expected_stride = 1;
  for (int64_t d = bank.dim() - 1; d >= 1; --d) {
    const int64_t sz = bank.size(d);
    if (sz > 1 && bank.stride(d) != expected_stride) {
      return false;
    }
    if (sz > 0) {
      expected_stride *= sz;
    }
  }
  return true;
}

static Tensor flat_bank_view(const Tensor &bank, const at::Device &dev,
                             const char *name, int64_t slots,
                             int64_t slot_stride, int64_t slot_width) {
  TORCH_CHECK(bank.defined(), "xllm_gdn_ext: bank '", name, "' is undefined");
  TORCH_CHECK(bank.device() == dev,
              "xllm_gdn_ext: bank '", name, "' device mismatch: got ",
              bank.device(), ", expected ", dev);
  TORCH_CHECK(is_inner_slot_contiguous(bank),
              "xllm_gdn_ext: bank '", name,
              "' must be contiguous within each slot (dim 1..end), got sizes=",
              bank.sizes(), ", strides=", bank.strides(),
              ", storage_offset=", bank.storage_offset());
  TORCH_CHECK(slots > 0 && slot_width > 0 && slot_stride >= slot_width,
              "xllm_gdn_ext: invalid bank '", name, "' geometry: slots=", slots,
              ", stride=", slot_stride, ", slot_width=", slot_width,
              " (sizes=", bank.sizes(), ", strides=", bank.strides(), ")");
  int64_t slots_span = 0;
  int64_t span = 0;
  TORCH_CHECK(!__builtin_mul_overflow(slots - 1, slot_stride, &slots_span) &&
                  !__builtin_add_overflow(slots_span, slot_width, &span),
              "xllm_gdn_ext: bank '", name,
              "' flat span overflows int64 (slots=", slots,
              ", stride=", slot_stride, ", slot_width=", slot_width, ")");
  const int64_t elem_sz = bank.element_size();
  const int64_t stor_bytes = static_cast<int64_t>(bank.storage().nbytes());
  TORCH_CHECK(elem_sz > 0 && stor_bytes >= 0 && (stor_bytes % elem_sz) == 0,
              "xllm_gdn_ext: bank '", name,
              "' has invalid storage metadata (elem_size=", elem_sz,
              ", storage_nbytes=", stor_bytes, ")");
  const int64_t stor_elems = stor_bytes / elem_sz;
  TORCH_CHECK(bank.storage_offset() >= 0 && bank.storage_offset() <= stor_elems &&
                  span <= stor_elems - bank.storage_offset(),
              "xllm_gdn_ext: bank '", name,
              "' flat span exceeds backing storage (storage_offset=",
              bank.storage_offset(), ", required_span=", span,
              ", storage_elems=", stor_elems,
              ", sizes=", bank.sizes(), ", strides=", bank.strides(), ")");
  // as_strided preserves bank.storage_offset() with zero allocation/copy!
  return bank.as_strided({span}, {1});
}

static void initialize(const std::string &cust_opapi_path) {
  if (!g_rt) {
    g_rt = std::make_unique<Runtime>(cust_opapi_path);
  }
}

static void mega_gdn_paged_decode(
    const Tensor &qkv,
    const Tensor &z,
    const Tensor &b,
    const Tensor &a,
    const Tensor &conv_weight,
    Tensor &conv_state,
    const Tensor &a_log,
    const Tensor &dt_bias,
    Tensor &ssm_state,
    const Tensor &pages,
    const Tensor &starts,
    const Tensor &num_accepted_tokens,
    const Tensor &norm_weight,
    Tensor &conv_out_scratch,
    Tensor &out,
    Tensor &workspace_buf,
    bool global_null) {
  TORCH_CHECK(g_rt != nullptr, "xllm_gdn_ext not initialized");
  TORCH_CHECK(conv_state.dim() == 3,
              "xllm_gdn_ext: mega_gdn_paged_decode expected 3D conv_state, got dim=",
              conv_state.dim(), " sizes=", conv_state.sizes());
  TORCH_CHECK(ssm_state.dim() == 4,
              "xllm_gdn_ext: mega_gdn_paged_decode expected 4D ssm_state, got dim=",
              ssm_state.dim(), " sizes=", ssm_state.sizes());
  TORCH_CHECK(pages.dim() == 2,
              "xllm_gdn_ext: mega_gdn_paged_decode expected 2D pages, got dim=",
              pages.dim(), " sizes=", pages.sizes());
  const auto dev = qkv.device();
  c10_npu::NPUGuard guard(dev);

  const int64_t slots = conv_state.size(0);
  TORCH_CHECK(ssm_state.size(0) >= slots,
              "xllm_gdn_ext: mega_gdn_paged_decode ssm_state slots=",
              ssm_state.size(0), " < conv_state slots=", slots);
  const int64_t conv_len = conv_state.size(1);
  const int64_t conv_dim = conv_state.size(2);
  const int64_t nv = ssm_state.size(1);
  const int64_t conv_stride = conv_state.stride(0);
  const int64_t ssm_stride = ssm_state.stride(0);
  const int64_t q_cap = pages.size(1);

  Tensor conv_flat = flat_bank_view(conv_state, dev, "conv_state", slots, conv_stride, conv_len * conv_dim);
  Tensor ssm_flat = flat_bank_view(ssm_state, dev, "ssm_state", slots, ssm_stride, nv * 128 * 128);

  AclCtx ctx;
  const aclTensor *d_qkv = ctx.wrap(qkv, dev, "qkv");
  const aclTensor *d_z = ctx.wrap(z, dev, "z");
  const aclTensor *d_b = ctx.wrap(b, dev, "b");
  const aclTensor *d_a = ctx.wrap(a, dev, "a");
  const aclTensor *d_cw = ctx.wrap(conv_weight, dev, "conv_weight");
  const aclTensor *d_cs = ctx.wrap(conv_flat, dev, "conv_state(flat)");
  const aclTensor *d_al = ctx.wrap(a_log, dev, "a_log");
  const aclTensor *d_dt = ctx.wrap(dt_bias, dev, "dt_bias");
  const aclTensor *d_ss = ctx.wrap(ssm_flat, dev, "ssm_state(flat)");
  const aclTensor *d_pg = ctx.wrap(pages, dev, "pages");
  const aclTensor *d_st = ctx.wrap(starts, dev, "starts");
  const aclTensor *d_ac = ctx.wrap(num_accepted_tokens, dev, "num_accepted_tokens");
  const aclTensor *d_nw = ctx.wrap(norm_weight, dev, "norm_weight");
  const aclTensor *d_co = ctx.wrap(conv_out_scratch, dev, "conv_out_scratch");
  const aclTensor *d_out = ctx.wrap(out, dev, "out");

  uint64_t ws_size = 0;
  aclOpExecutor *executor = nullptr;
  const aclnnStatus q_ret = g_rt->decode_query(
      d_qkv, d_z, d_b, d_a, d_cw, d_cs, d_al, d_dt, d_ss,
      d_pg, d_st, d_ac, d_nw,
      true, conv_stride, ssm_stride, global_null, true, q_cap, slots,
      d_co, d_cs, d_ss, d_out,
      &ws_size, &executor);
  TORCH_CHECK(q_ret == 0, "aclnnMegaGdnMtpDecodeGetWorkspaceSize failed: ", q_ret,
              " detail: ", aclGetRecentErrMsg());

  Tensor ws_holder;
  void *ws_ptr = nullptr;
  if (ws_size > 0) {
    if (workspace_buf.defined() && workspace_buf.device() == dev &&
        workspace_buf.is_contiguous() && workspace_buf.scalar_type() == at::kByte &&
        static_cast<uint64_t>(workspace_buf.numel()) >= ws_size) {
      ws_holder = workspace_buf;
    } else {
      ws_holder = at::empty({static_cast<int64_t>(ws_size)}, qkv.options().dtype(at::kByte));
    }
    ws_ptr = ws_holder.data_ptr();
  }

  auto stream = c10_npu::getCurrentNPUStream(dev.index());
  ctx.record_all(stream);
  if (ws_holder.defined()) {
    c10_npu::NPUCachingAllocator::recordStream(ws_holder.storage().data_ptr(), stream);
  }
  const aclnnStatus l_ret = g_rt->decode_launch(ws_ptr, ws_size, executor, stream.stream());
  TORCH_CHECK(l_ret == 0, "aclnnMegaGdnMtpDecode failed: ", l_ret,
              " detail: ", aclGetRecentErrMsg());
}

static void mega_gdn_paged_prefill(
    const Tensor &mixed_qkv,
    const Tensor &b,
    const Tensor &a,
    const Tensor &z,
    const Tensor &conv_weight,
    Tensor &conv_state,
    const Tensor &a_log,
    const Tensor &dt_bias,
    const Tensor &conv_read_indices,
    const Tensor &conv_write_indices,
    const Tensor &ssm_read_indices,
    const Tensor &ssm_write_indices,
    Tensor &ssm_cache,
    const Tensor &mask_lower,
    const Tensor &mask_full,
    const Tensor &minus_identity,
    const Tensor &cu_seqlens,
    const Tensor &norm_weight,
    Tensor &out,
    Tensor &workspace_buf,
    int64_t num_matrices,
    bool global_null) {
  TORCH_CHECK(g_rt != nullptr, "xllm_gdn_ext not initialized");
  TORCH_CHECK(conv_state.dim() == 3,
              "xllm_gdn_ext: mega_gdn_paged_prefill expected 3D conv_state, got dim=",
              conv_state.dim(), " sizes=", conv_state.sizes());
  TORCH_CHECK(ssm_cache.dim() == 4,
              "xllm_gdn_ext: mega_gdn_paged_prefill expected 4D ssm_cache, got dim=",
              ssm_cache.dim(), " sizes=", ssm_cache.sizes());
  const auto dev = mixed_qkv.device();
  c10_npu::NPUGuard guard(dev);

  const int64_t conv_slots = conv_state.size(0);
  const int64_t conv_len = conv_state.size(1);
  const int64_t conv_dim = conv_state.size(2);
  const int64_t ssm_slots = ssm_cache.size(0);
  const int64_t nv = ssm_cache.size(1);
  const int64_t conv_stride = conv_state.stride(0);
  const int64_t ssm_stride = ssm_cache.stride(0);

  Tensor conv_flat = flat_bank_view(conv_state, dev, "conv_state", conv_slots, conv_stride, conv_len * conv_dim);
  Tensor ssm_flat = flat_bank_view(ssm_cache, dev, "ssm_cache", ssm_slots, ssm_stride, nv * 128 * 128);

  AclCtx ctx;
  const aclTensor *d_qkv = ctx.wrap(mixed_qkv, dev, "mixed_qkv");
  const aclTensor *d_b = ctx.wrap(b, dev, "b");
  const aclTensor *d_a = ctx.wrap(a, dev, "a");
  const aclTensor *d_z = ctx.wrap(z, dev, "z");
  const aclTensor *d_cw = ctx.wrap(conv_weight, dev, "conv_weight");
  const aclTensor *d_cs = ctx.wrap(conv_flat, dev, "conv_state(flat)");
  const aclTensor *d_al = ctx.wrap(a_log, dev, "a_log");
  const aclTensor *d_dt = ctx.wrap(dt_bias, dev, "dt_bias");
  const aclTensor *d_cri = ctx.wrap(conv_read_indices, dev, "conv_read_indices");
  const aclTensor *d_cwi = ctx.wrap(conv_write_indices, dev, "conv_write_indices");
  const aclTensor *d_sri = ctx.wrap(ssm_read_indices, dev, "ssm_read_indices");
  const aclTensor *d_swi = ctx.wrap(ssm_write_indices, dev, "ssm_write_indices");
  const aclTensor *d_ss = ctx.wrap(ssm_flat, dev, "ssm_cache(flat)");
  const aclTensor *d_ml = ctx.wrap(mask_lower, dev, "mask_lower");
  const aclTensor *d_mf = ctx.wrap(mask_full, dev, "mask_full");
  const aclTensor *d_mi = ctx.wrap(minus_identity, dev, "minus_identity");
  const aclTensor *d_cu = ctx.wrap(cu_seqlens, dev, "cu_seqlens");
  const aclTensor *d_nw = ctx.wrap(norm_weight, dev, "norm_weight");
  const aclTensor *d_out = ctx.wrap(out, dev, "out");

  const int64_t ffts = g_rt->ffts_addr();
  uint64_t ws_size = 0;
  aclOpExecutor *executor = nullptr;
  const aclnnStatus q_ret = g_rt->prefill_query(
      d_qkv, d_b, d_a, d_z, d_cw, d_cs, d_al, d_dt,
      d_cri, d_cwi, d_sri, d_swi, d_ss,
      d_ml, d_mf, d_mi, d_cu, d_nw,
      ffts, num_matrices,
      conv_stride, ssm_stride, conv_slots, conv_len, ssm_slots, global_null,
      d_out, d_cs, d_ss,
      &ws_size, &executor);
  TORCH_CHECK(q_ret == 0, "aclnnMegaGdnPrefillOpGetWorkspaceSize failed: ", q_ret,
              " detail: ", aclGetRecentErrMsg());

  Tensor ws_holder;
  void *ws_ptr = nullptr;
  if (ws_size > 0) {
    if (workspace_buf.defined() && workspace_buf.device() == dev &&
        workspace_buf.is_contiguous() && workspace_buf.scalar_type() == at::kByte &&
        static_cast<uint64_t>(workspace_buf.numel()) >= ws_size) {
      ws_holder = workspace_buf;
    } else {
      ws_holder = at::empty({static_cast<int64_t>(ws_size)}, mixed_qkv.options().dtype(at::kByte));
    }
    ws_ptr = ws_holder.data_ptr();
  }

  auto stream = c10_npu::getCurrentNPUStream(dev.index());
  ctx.record_all(stream);
  if (ws_holder.defined()) {
    c10_npu::NPUCachingAllocator::recordStream(ws_holder.storage().data_ptr(), stream);
  }
  const aclnnStatus l_ret = g_rt->prefill_launch(ws_ptr, ws_size, executor, stream.stream());
  TORCH_CHECK(l_ret == 0, "aclnnMegaGdnPrefillOp failed: ", l_ret,
              " detail: ", aclGetRecentErrMsg());
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("initialize", &initialize, "Initialize custom xllm GDN opapi library");
  m.def("mega_gdn_paged_decode", &mega_gdn_paged_decode, "Paged discrete-SSM MegaGdnMtpDecode");
  m.def("mega_gdn_paged_prefill", &mega_gdn_paged_prefill, "Padded-bank MegaGdnPrefillOp");
}
