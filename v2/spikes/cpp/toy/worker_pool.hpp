// A fixed set of threads that run one loop at a time, for stepping many games in parallel.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace toy {

class WorkerPool {
public:
    using Body = std::function<void(std::size_t)>;

    explicit WorkerPool(std::size_t threads);
    ~WorkerPool();
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;
    WorkerPool(WorkerPool&&) = delete;
    WorkerPool& operator=(WorkerPool&&) = delete;

    std::size_t size() const { return workers_.size(); }

    // Calls body(i) once for every i in [0, count) on the pool's threads, and returns when
    // all calls have finished. The calling thread waits and does none of the work.
    // `body` must not throw, and two calls with different i must not write the same memory.
    void parallel_for(std::size_t count, const Body& body);

private:
    void worker_loop();

    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    // Guarded by mutex_.
    const Body* body_ = nullptr;
    std::size_t count_ = 0;
    std::size_t chunk_ = 1;
    std::size_t active_ = 0;
    std::uint64_t generation_ = 0;
    bool stopping_ = false;

    // The next index nobody has claimed yet. Workers claim a chunk with one atomic add.
    std::atomic<std::size_t> next_{0};

    // Declared last: jthread joins in its destructor, and the threads use every member above.
    std::vector<std::jthread> workers_;
};

}  // namespace toy
