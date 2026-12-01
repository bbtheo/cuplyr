// src/memory_resource.cpp
//
// The RMM device memory resource cuplyr installs at load time (F57), and
// gpu_sync().
//
// Without one, every device allocation is a raw cudaMalloc/cudaFree
// (rmm's default cuda_memory_resource). cuplyr allocates many short-lived
// columns per call, so .onLoad installs either
//   "pool":  pool_memory_resource over a cuplyr-owned cuda_memory_resource, or
//   "async": cuda_async_memory_resource (cudaMallocAsync's own pool; the default),
// wrapped in a counting node (cuplyr_mr.hpp's StatsNode) so `used` (bytes
// currently allocated from it) is exact and cheap to read. cuplyr's resources
// follow RMM's resource_ref model, on RMM 26.02 and later; cuplyr_mr.hpp
// explains the handle/node scheme and how the two RMM generations differ.
//
// Lifetime: one resource per process, never freed. device_buffer deallocates
// through the resource it came from, long after the call that allocated it, and
// RMM's "current resource" is per copy of this library: a copy loaded from
// another path (R/binding.R reuses the one DLL named "cuplyr" a session already
// has, so a pkgload::load_all() reload adds none) has its own copy of RMM's
// per-device map, while libcudf stays bound to the map of the first copy loaded
// in the process. So a resource one copy made can still be referenced from
// another copy's map and from columns any copy created; no copy can know it is
// unreferenced. The first load with the switch on creates it; no load or unload
// ever deletes it (nor at process exit: the CUDA context may already be gone).
//
// Every later load makes that same resource current in its own copy's map, so
// its allocations go through it. It finds the resource through the copies
// already loaded, not through R state: each copy exports
// cuplyr_process_mr_v3(), which returns the resource it uses, and a new copy
// walks the loaded objects (dl_iterate_phdr()) for other `cuplyr.so` files and
// asks them. What it gets back is checked by magic number, layout version and
// size before use (a copy built from other sources may be loaded too). Nothing
// in the R session can forge, clobber or carry over such a pointer (round 2's
// R option could be all three), and copies are never unmapped (below), so a
// pointer returned is always live.
//
// Every copy of the library is pinned (RTLD_NODELETE) at its first install
// call: the resource's vtables, the map libcudf is bound to, and the finalizers
// of every column a copy created live in that copy's code and data, so a
// dyn.unload() (pkgload::unload()) must not unmap it. On RMM 26.10 the
// per-device map holds an owning type-erased resource (cuda::mr::any_resource)
// whose vtable is code in the copy that installed it, so the pinning is what
// keeps that map entry callable from every other copy and at process exit.
//
// The switches (enabled, kind, initial size, release threshold) are read by the
// first load that creates the resource; a later load reuses whatever exists
// (.onLoad asks gpu_mr_exists() first and then doesn't read them at all).
//
// Giving memory back (F65). RMM's pool never shrinks, so under "pool" memory it
// grew to is held until the process exits. The async resource's cudaMemPool_t
// has a release threshold, and by default cuplyr leaves it at "the whole card"
// (nullopt: RMM then uses the device total), so the async pool caches freed
// memory for reuse exactly like the pool does, at every data size.
// gpu_mr_release() (gpu_gc()) syncs and trims the pool to zero on demand.
//
// An opt-in threshold exists too (cuplyr.release_threshold). CUDA applies it to
// the pool's whole reservation, memory in use included: at every synchronisation
// (which libcudf also does inside many calls, not only at collect()) unused
// memory is released until the reservation is at or below the threshold. A
// session that holds more than the threshold therefore keeps nothing cached and
// every allocation goes to the driver, at about plain-cudaMalloc speed. A
// threshold of 0 must be an explicit optional(0), since nullopt means "the whole
// card". The initial size only primes the pool (allocate and free that much once).

#include "cuplyr_mr.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <link.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Rcpp.h>

namespace {

using cuplyr::mr::pool_mr;
using cuplyr::mr::StatsNode;

constexpr std::uint64_t kMagic = 0x52'4d'72'79'6c'70'75'63ULL;  // "cuplyrMR"
// Layout version of Installed. Bump it, and the version in the name of
// cuplyr_process_mr_v3(), when the struct changes: a resource from a copy with
// another layout is not used.
constexpr std::uint32_t kAbi = 3;

struct Installed {
  // Keep these three first: they are read before trusting the rest.
  std::uint64_t magic = kMagic;
  std::uint32_t abi = kAbi;
  std::uint32_t size = 0;                                 // sizeof(Installed)
  std::string kind;                                       // "pool" or "async"
  std::unique_ptr<rmm::mr::cuda_memory_resource> cuda;    // the pool's upstream
  std::unique_ptr<pool_mr> pool;
  std::unique_ptr<rmm::mr::cuda_async_memory_resource> async;
  StatsNode* stats = nullptr;                             // the installed (current) resource; never freed
};

// The process's resource as seen by this copy of the library (nullptr: none
// yet, or this copy hasn't looked).
Installed* g_inst = nullptr;

constexpr std::size_t kAlign = 256;

std::size_t align_down(std::size_t n) { return n - (n % kAlign); }

// Keep this copy of the library mapped for the rest of the process (see the
// file comment). The handle is intentionally never closed.
void pin_this_library() {
  static bool pinned = false;
  if (pinned) return;
  Dl_info info;
  if (dladdr(reinterpret_cast<void*>(&pin_this_library), &info) != 0 && info.dli_fname != nullptr) {
    pinned = dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE) != nullptr;
  }
}

bool valid(const Installed* inst) {
  return inst != nullptr && inst->magic == kMagic && inst->abi == kAbi &&
         inst->size == sizeof(Installed);
}

// The resource another loaded copy of the library uses, or nullptr.
Installed* find_in_other_copies() {
  std::vector<std::string> paths;
  dl_iterate_phdr(
      [](dl_phdr_info* info, std::size_t, void* data) -> int {
        std::string name = info->dlpi_name != nullptr ? info->dlpi_name : "";
        const std::string so = "/cuplyr.so";
        if (name.size() > so.size() && name.compare(name.size() - so.size(), so.size(), so) == 0) {
          static_cast<std::vector<std::string>*>(data)->push_back(name);
        }
        return 0;
      },
      &paths);
  // dlopen() outside the dl_iterate_phdr() callback, which holds the loader lock.
  for (const auto& path : paths) {
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) continue;
    auto* fn = reinterpret_cast<void* (*)()>(dlsym(handle, "cuplyr_process_mr_v3"));
    auto* inst = fn != nullptr ? static_cast<Installed*>(fn()) : nullptr;
    dlclose(handle);  // drops only the reference dlopen() just added
    if (valid(inst)) return inst;
  }
  return nullptr;
}

// `release_threshold`: NaN or negative = none (nullopt: the device total, so no
// automatic release); otherwise the async pool's release threshold in bytes, 0
// included. Ignored under "pool".
Installed* create(const std::string& kind, double initial, double release_threshold) {
  if (kind != "pool" && kind != "async") {
    Rcpp::stop("gpu_mr_install(): unknown resource kind '%s'", kind.c_str());
  }
  auto [free_b, total_b] = rmm::available_device_memory();
  (void)total_b;
  std::size_t cap = align_down(static_cast<std::size_t>(0.9 * static_cast<double>(free_b)));
  std::size_t want = initial > 0 ? static_cast<std::size_t>(std::min(initial, 9e18)) : 0;
  std::size_t init = align_down(std::min(want, cap));

  auto inst = std::make_unique<Installed>();
  inst->size = sizeof(Installed);
  inst->kind = kind;
  try {
    std::optional<rmm::device_async_resource_ref> top;
    if (kind == "pool") {
      inst->cuda = std::make_unique<rmm::mr::cuda_memory_resource>();
      inst->pool = cuplyr::mr::make_pool(*inst->cuda, init);
      top.emplace(*inst->pool);
    } else {
      // The initial size only primes the pool (0: no priming). The release
      // threshold is nullopt (RMM: the device total, no automatic release)
      // unless one was configured; a configured 0 stays an explicit optional(0).
      std::optional<std::size_t> threshold;
      if (!std::isnan(release_threshold) && release_threshold >= 0) {
        threshold = static_cast<std::size_t>(std::min(release_threshold, 9e18));
      }
      inst->async = std::make_unique<rmm::mr::cuda_async_memory_resource>(
          init > 0 ? std::optional<std::size_t>(init) : std::nullopt, threshold);
      top.emplace(*inst->async);
    }
    inst->stats = new StatsNode(*top);  // never destroyed (see the file comment)
  } catch (const std::exception& e) {
    Rcpp::stop("could not create the %s memory resource: %s", kind.c_str(), e.what());
  }
  return inst.release();
}

}  // namespace

// The resource this copy uses, for later copies (see the file comment).
extern "C" __attribute__((visibility("default"))) void* cuplyr_process_mr_v3() {
  return g_inst;
}

// Make the process's resource current for this copy of the library, creating
// it first when none exists and `enabled` (see the file comment): `kind` is
// "pool" or "async", `initial` the initial size in bytes (clamped to 90% of the
// device's free memory), `release_threshold` the async pool's release threshold
// in bytes (NA or negative: none, the default; 0 is a real threshold; ignored
// under "pool"). Returns the kind of the resource now current ("pool"/"async"),
// or "cuda" when there is none.
// [[Rcpp::export]]
std::string gpu_mr_install(bool enabled, std::string kind, double initial,
                           double release_threshold) {
  pin_this_library();
  if (g_inst == nullptr) {
    Installed* found = find_in_other_copies();
    if (found == nullptr && !enabled) return "cuda";
    g_inst = found != nullptr ? found : create(kind, initial, release_threshold);
    cuplyr::mr::make_current(g_inst->stats);
  }
  return g_inst->kind;
}

// c(pool_bytes, pool_used_bytes) of the installed resource, NA, NA if none.
// pool_bytes: what the resource holds from the device (the pool's size, or the
// async pool's reserved memory). pool_used_bytes: bytes currently allocated
// from it.
// [[Rcpp::export]]
Rcpp::NumericVector gpu_mr_state() {
  if (g_inst == nullptr) {
    return Rcpp::NumericVector::create(NA_REAL, NA_REAL);
  }
  double held = 0;
  if (g_inst->pool) {
    held = static_cast<double>(g_inst->pool->pool_size());
  } else {
    std::uint64_t reserved = 0;
    if (cudaMemPoolGetAttribute(g_inst->async->pool_handle(), cudaMemPoolAttrReservedMemCurrent,
                                &reserved) == cudaSuccess) {
      held = static_cast<double>(reserved);
    }
  }
  double used = static_cast<double>(g_inst->stats->bytes().value);
  return Rcpp::NumericVector::create(held, used);
}

// Give back the memory the async pool holds unused: wait for outstanding work
// (memory backing in-flight async frees is released only once they complete),
// then trim the pool to zero. No-op under "pool" (RMM's pool can't shrink) and
// when there is no resource.
// [[Rcpp::export]]
void gpu_mr_release() {
  if (g_inst == nullptr || !g_inst->async) return;
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    Rcpp::stop("CUDA error (gpu_mr_release): %s", cudaGetErrorString(err));
  }
  err = cudaMemPoolTrimTo(g_inst->async->pool_handle(), 0);
  if (err != cudaSuccess) {
    Rcpp::stop("CUDA error (gpu_mr_release): %s", cudaGetErrorString(err));
  }
}

// The async pool's current release threshold in bytes
// (cudaMemPoolAttrReleaseThreshold). NA when this copy of the library has no
// async resource current (the resource is "pool", there is none, or this copy
// hasn't run gpu_mr_install() yet) or the attribute can't be read.
// [[Rcpp::export]]
double gpu_mr_release_threshold() {
  if (g_inst == nullptr || !g_inst->async) return NA_REAL;
  std::uint64_t threshold = 0;
  if (cudaMemPoolGetAttribute(g_inst->async->pool_handle(), cudaMemPoolAttrReleaseThreshold,
                              &threshold) != cudaSuccess) {
    return NA_REAL;
  }
  return static_cast<double>(threshold);
}

// Whether the process already has its resource: this copy uses one, or another
// loaded copy does (see the file comment). gpu_mr_install() then reuses it and
// ignores its arguments, so .onLoad doesn't read the switches.
// [[Rcpp::export]]
bool gpu_mr_exists() {
  return g_inst != nullptr || find_in_other_copies() != nullptr;
}

// The kind of the resource current for this copy ("pool"/"async"), or "cuda"
// when none.
// [[Rcpp::export]]
std::string gpu_mr_kind() {
  return g_inst == nullptr ? std::string("cuda") : g_inst->kind;
}

// Wait until all work queued on the device has finished.
// [[Rcpp::export]]
void gpu_sync_device() {
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    Rcpp::stop("CUDA error (gpu_sync): %s", cudaGetErrorString(err));
  }
}
