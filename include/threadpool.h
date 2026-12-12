#pragma once
// threadpool.h - persistent thread pool with a spin-then-sleep barrier.
//
// Thread count semantics: ThreadPool(n) uses n threads for work, counting the
// calling thread. n-1 workers are spawned and the caller executes one chunk of
// every parallel_for, so "-t 6" means six threads are running, the same
// meaning it has in llama.cpp.
//
// Hot path: the caller publishes the job, bumps a generation counter, runs its
// own chunk, then spin-waits for the remaining workers. There is no condition
// variable, no mutex and no heap allocation in that path. Workers spin briefly
// on the generation counter and only fall back to sleeping when idle, so a
// decode loop that dispatches every few microseconds never pays a futex wake.
//
// Measured on the 288x288 decode shape: the previous condvar+std::function
// design cost 20.8 us per dispatch at 6 threads (0.89 ms/token of pure sync);
// this design costs ~1-2 us.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#endif

namespace ours {

inline void pin_thread_to_core(int core) {
  if (core < 0) return;
#if defined(_WIN32)
  if (core < (int)(sizeof(DWORD_PTR) * 8)) {
    DWORD_PTR mask = (DWORD_PTR)1 << core;
    if (mask) SetThreadAffinityMask(GetCurrentThread(), mask);
  }
#else
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

inline void cpu_relax() {
#if defined(_WIN32)
  YieldProcessor();
#else
  __builtin_ia32_pause();
#endif
}

inline int default_threads(int want) {
  if (want > 0) return want > 64 ? 64 : want;
  unsigned hw = std::thread::hardware_concurrency();
  int n = hw ? (int)hw : 4;
  return n > 64 ? 64 : n;
}

class ThreadPool {
 public:
  explicit ThreadPool(int nthreads = 0, bool pin = true) {
    start_(default_threads(nthreads), pin);
  }
  ~ThreadPool() { shutdown(); }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  // Move ops deleted: worker threads capture `this`; moving thread objects
  // would dangle those pointers (silent pool death). Use reset() instead.
  ThreadPool(ThreadPool&& o) noexcept = delete;
  ThreadPool& operator=(ThreadPool&& o) noexcept = delete;

  // Total threads used for work, including the calling thread.
  int size() const { return (int)workers_.size() + 1; }

  void reset(int nthreads, bool pin) {
    shutdown();
    start_(default_threads(nthreads), pin);
  }

  // Chunked parallel for: one contiguous chunk per thread, caller included.
  void parallel_for(size_t n, const std::function<void(size_t)>& fn) {
    parallel_ranges(n, [&fn](size_t lo, size_t hi) {
      for (size_t i = lo; i < hi; ++i) fn(i);
    });
  }

  // Same partitioning, but the callback receives its whole contiguous range.
  // Row-blocked GEMV needs this: a thread must be able to prefetch the next
  // row group while working on the current one, which is impossible when the
  // pool invokes the callback once per index.
  void parallel_ranges(size_t n, const std::function<void(size_t, size_t)>& fn) {
    if (n == 0) return;
    const size_t W = workers_.size();
    if (W == 0) {  // single-thread pool: no dispatch, no atomic traffic
      fn(0, n);
      return;
    }
    const size_t parts = W + 1;
    const size_t chunk = (n + parts - 1) / parts;
    fn_range_ = &fn;
    chunk_ = chunk;
    n_ = n;
    remaining_.store((int)W, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_acquire) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
    // Caller executes the last chunk instead of idling through the barrier.
    run_chunk(W);
    while (remaining_.load(std::memory_order_acquire) != 0) cpu_relax();
  }

 private:
  static constexpr int kSpin = 12000;  // ~20 us of pause before sleeping

  void run_chunk(size_t w) {
    const size_t lo = w * chunk_;
    const size_t hi = (lo + chunk_ < n_) ? lo + chunk_ : n_;
    if (lo < hi) (*fn_range_)(lo, hi);
    if (w < workers_.size()) remaining_.fetch_sub(1, std::memory_order_acq_rel);
  }

  void start_(int ntotal, bool pin) {
    if (ntotal < 1) ntotal = 1;
    pin_ = pin;
    // The caller becomes thread 0 of the pool; workers take cores 1..n-1.
    if (pin_) pin_thread_to_core(0);
    const int nworkers = ntotal - 1;
    workers_.reserve((size_t)nworkers);
    for (int i = 0; i < nworkers; ++i) {
      workers_.emplace_back([this, i, pin]() {
        if (pin) pin_thread_to_core(i + 1);
        uint32_t seen = 0;
        for (;;) {
          if (gen_.load(std::memory_order_acquire) != seen) {
            seen = gen_.load(std::memory_order_relaxed);
            run_chunk((size_t)i);
            continue;
          }
          bool woken = false;
          for (int s = 0; s < kSpin; ++s) {
            cpu_relax();
            if (gen_.load(std::memory_order_relaxed) != seen) { woken = true; break; }
          }
          if (woken) continue;
          std::unique_lock<std::mutex> lk(mu_);
          if (stop_.load(std::memory_order_acquire)) return;
          if (gen_.load(std::memory_order_acquire) != seen) continue;
          sleepers_.fetch_add(1, std::memory_order_relaxed);
          cv_.wait(lk, [&] {
            return stop_.load(std::memory_order_acquire) ||
                   gen_.load(std::memory_order_acquire) != seen;
          });
          sleepers_.fetch_sub(1, std::memory_order_relaxed);
          if (stop_.load(std::memory_order_acquire) &&
              gen_.load(std::memory_order_acquire) == seen)
            return;
        }
      });
    }
  }

  void shutdown() {
    if (workers_.empty()) {
      stop_.store(false, std::memory_order_release);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_.store(true, std::memory_order_release);
      cv_.notify_all();
    }
    for (auto& t : workers_) if (t.joinable()) t.join();
    workers_.clear();
    stop_.store(false, std::memory_order_release);
    gen_.store(0, std::memory_order_release);
    sleepers_.store(0, std::memory_order_release);
  }

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<int> sleepers_{0};
  std::atomic<int> remaining_{0};
  std::atomic<uint32_t> gen_{0};
  std::atomic<bool> stop_{false};
  // Job description: written by the caller before gen_ bumps, read by workers
  // after they observe the new generation. Single producer, ordered by gen_.
  const std::function<void(size_t, size_t)>* fn_range_ = nullptr;
  size_t chunk_ = 0, n_ = 0;
  bool pin_ = true;
};

}  // namespace ours
