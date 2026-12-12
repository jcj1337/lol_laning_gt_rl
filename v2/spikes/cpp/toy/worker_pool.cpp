#include "worker_pool.hpp"

#include <algorithm>

namespace toy {

WorkerPool::WorkerPool(std::size_t threads) {
    workers_.reserve(threads);
    for (std::size_t t = 0; t < threads; ++t) {
        workers_.emplace_back([this] { worker_loop(); });
    }
}

WorkerPool::~WorkerPool() {
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
}

void WorkerPool::parallel_for(std::size_t count, const Body& body) {
    if (count == 0 || workers_.empty()) {
        for (std::size_t i = 0; i < count; ++i) {
            body(i);
        }
        return;
    }
    {
        const std::lock_guard lock(mutex_);
        body_ = &body;
        count_ = count;
        // Several chunks per thread, so a thread that is descheduled does not hold up a large share.
        chunk_ = std::max<std::size_t>(1, count / (workers_.size() * 8));
        next_.store(0, std::memory_order_relaxed);
        active_ = workers_.size();
        ++generation_;
    }
    wake_.notify_all();
    std::unique_lock lock(mutex_);
    done_.wait(lock, [this] { return active_ == 0; });
    body_ = nullptr;
}

void WorkerPool::worker_loop() {
    std::uint64_t seen = 0;
    std::unique_lock lock(mutex_);
    for (;;) {
        wake_.wait(lock, [&] { return stopping_ || generation_ != seen; });
        if (stopping_) {
            return;
        }
        seen = generation_;
        const Body& body = *body_;
        const std::size_t count = count_;
        const std::size_t chunk = chunk_;
        lock.unlock();
        for (;;) {
            const std::size_t begin = next_.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= count) {
                break;
            }
            const std::size_t end = std::min(count, begin + chunk);
            for (std::size_t i = begin; i < end; ++i) {
                body(i);
            }
        }
        lock.lock();
        if (--active_ == 0) {
            done_.notify_one();
        }
    }
}

}  // namespace toy
