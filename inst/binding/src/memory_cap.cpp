// src/memory_cap.cpp
//
// Test hook for streaming (#9): gpu_test_memory_cap(bytes) simulates a small
// GPU. A node (cuplyr_mr.hpp's Forwarder) sits on top of the current device
// resource, counts the bytes outstanding through it and throws
// rmm::out_of_memory when an allocation would take them past `bytes`, the way
// a full device does (so a streaming bug fails as an out-of-memory error at the
// cap, not on the real card). It records the high-water mark of the bytes
// outstanding. gpu_test_memory_cap(0) takes it off again.
//
// Lifetime: same rule as oom_inject.cpp and alloc_tracking.cpp. A device_buffer
// deallocates through the resource it was allocated from, possibly long after
// the cap was removed, so a node is never destroyed; it only stops being
// current (and stops limiting). Every install makes a new node, so each starts
// with nothing outstanding and a new peak. Only buffers allocated while a node
// was current count against it.

#include "cuplyr_mr.hpp"

#include <rmm/error.hpp>

#include <Rcpp.h>

#include <atomic>
#include <cstdint>

namespace {

class CapNode final : public cuplyr::mr::Forwarder {
 public:
  CapNode(cuplyr::mr::any_mr upstream, std::int64_t cap)
      : Forwarder(std::move(upstream)), cap_(cap) {}

  void* allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t align) override {
    const auto b = static_cast<std::int64_t>(bytes);
    const std::int64_t cap = cap_.load(std::memory_order_relaxed);
    if (cap > 0 && used_.load(std::memory_order_relaxed) + b > cap) {
      throw rmm::out_of_memory("out_of_memory: allocation would pass the test memory cap (gpu_test_memory_cap)");
    }
    void* ptr = Forwarder::allocate(stream, bytes, align);  // throws: nothing counted
    const std::int64_t now = used_.fetch_add(b, std::memory_order_relaxed) + b;
    std::int64_t peak = peak_.load(std::memory_order_relaxed);
    while (now > peak && !peak_.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
    return ptr;
  }

  void deallocate(cuda::stream_ref stream, void* ptr, std::size_t bytes,
                  std::size_t align) noexcept override {
    Forwarder::deallocate(stream, ptr, bytes, align);
    used_.fetch_sub(static_cast<std::int64_t>(bytes), std::memory_order_relaxed);
  }

  std::int64_t cap() const { return cap_.load(std::memory_order_relaxed); }
  void lift() { cap_.store(0, std::memory_order_relaxed); }
  std::int64_t used() const { return used_.load(std::memory_order_relaxed); }
  std::int64_t peak() const { return peak_.load(std::memory_order_relaxed); }

 private:
  std::atomic<std::int64_t> cap_;  // 0: not limiting any more
  std::atomic<std::int64_t> used_{0};
  std::atomic<std::int64_t> peak_{0};
};

CapNode* g_top = nullptr;   // the cap while it is installed, else nullptr
CapNode* g_last = nullptr;  // the newest node: what the state reports

}  // namespace

// Cap the device memory cuplyr may allocate at `bytes`; 0 removes the cap.
// Installing again replaces the cap and starts a new peak.
// [[Rcpp::export]]
void gpu_test_memory_cap(double bytes) {
  if (!(bytes >= 0)) Rcpp::stop("bytes must be >= 0");
  if (g_top != nullptr) {
    // Pop only if nothing was pushed on top meanwhile; otherwise it stays in
    // the chain as a pass-through that no longer limits.
    g_top->lift();
    if (cuplyr::mr::is_current(g_top)) {
      cuplyr::mr::make_current_prev(g_top);
    }
    g_top = nullptr;
  }
  if (bytes > 0) {
    g_top = new CapNode(cuplyr::mr::current_copy(), static_cast<std::int64_t>(bytes));  // never destroyed
    g_last = g_top;
    cuplyr::mr::make_current(g_top);
  }
}

// list(cap, used, peak) in bytes: the installed cap (0 when none) and the bytes
// outstanding through the newest cap node and its high-water mark (those of the
// last cap once it is removed; 0 before any).
// [[Rcpp::export]]
Rcpp::List gpu_test_memory_cap_state() {
  const double cap = g_top ? static_cast<double>(g_top->cap()) : 0.0;
  const double used = g_last ? static_cast<double>(g_last->used()) : 0.0;
  const double peak = g_last ? static_cast<double>(g_last->peak()) : 0.0;
  return Rcpp::List::create(Rcpp::_["cap"] = cap, Rcpp::_["used"] = used, Rcpp::_["peak"] = peak);
}
