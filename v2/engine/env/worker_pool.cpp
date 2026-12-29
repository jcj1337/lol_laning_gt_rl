#include "worker_pool.hpp"

namespace lanesim::env {

WorkerPool::WorkerPool(std::size_t shares) : shares_(shares) {
    threads_.reserve(shares_ - 1);
    for (std::size_t share = 1; share < shares_; ++share) {
        threads_.emplace_back(&WorkerPool::wait_and_work, this, share);
    }
}

WorkerPool::~WorkerPool() {
    {
        const std::lock_guard lock(mutex_);
        closing_ = true;
    }
    start_.notify_all();
    for (std::thread& thread : threads_) {
        thread.join();
    }
}

void WorkerPool::wait_and_work(std::size_t share) {
    std::uint64_t seen_round = 0;
    while (true) {
        Function function = nullptr;
        const void* context = nullptr;
        {
            std::unique_lock lock(mutex_);
            start_.wait(lock, [&] { return closing_ || round_ != seen_round; });
            if (closing_) {
                return;
            }
            seen_round = round_;
            function = function_;
            context = context_;
        }
        function(context, share);
        {
            const std::lock_guard lock(mutex_);
            unfinished_ -= 1;
        }
        done_.notify_one();
    }
}

void WorkerPool::run_round(Function function, const void* context) {
    {
        const std::lock_guard lock(mutex_);
        function_ = function;
        context_ = context;
        unfinished_ = shares_ - 1;
        round_ += 1;
    }
    start_.notify_all();
    function(context, 0);
    std::unique_lock lock(mutex_);
    done_.wait(lock, [&] { return unfinished_ == 0; });
}

}  // namespace lanesim::env
