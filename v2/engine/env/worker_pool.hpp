// Threads that wait for work, for the batches of games. A round of work is split into shares, one
// thread takes one share, and the caller waits until the round is over.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace lanesim::env {

class WorkerPool {
public:
    // `shares` is at least 1. The calling thread does share 0, so one thread fewer is started.
    explicit WorkerPool(std::size_t shares);
    ~WorkerPool();
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;
    WorkerPool(WorkerPool&&) = delete;
    WorkerPool& operator=(WorkerPool&&) = delete;

    std::size_t shares() const { return shares_; }

    // Calls `work(share)` once for every share, each on its own thread, and returns when all are
    // done. Nothing in `work` may throw. The shares must not write to the same memory.
    template <typename Work>
    void run(const Work& work) {
        run_round([](const void* context, std::size_t share) { (*static_cast<const Work*>(context))(share); }, &work);
    }

    // Share s of n things is those from first_of(s, n) up to first_of(s + 1, n).
    std::size_t first_of(std::size_t share, std::size_t n) const { return share * n / shares_; }

private:
    // What a round does, as a plain function and a pointer to the object it is called for. The
    // object stays on the caller's stack, which outlives the round.
    using Function = void (*)(const void* context, std::size_t share);

    void run_round(Function function, const void* context);
    void wait_and_work(std::size_t share);

    // The threads wait on `start_` for `round_` to change, do their share, and count themselves off
    // `unfinished_`. Every field below is read and written under `mutex_`.
    std::size_t shares_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    std::uint64_t round_ = 0;
    std::size_t unfinished_ = 0;
    Function function_ = nullptr;
    const void* context_ = nullptr;
    bool closing_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace lanesim::env
