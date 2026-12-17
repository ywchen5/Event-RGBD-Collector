#include "prophesee_processor.hpp"
#include "logger.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <numeric>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
int64_t steadyNowUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

template<typename T>
void updateAtomicMax(std::atomic<T> &target, T value) {
    T current = target.load(std::memory_order_relaxed);
    while (current < value &&
           !target.compare_exchange_weak(current, value,
                                         std::memory_order_relaxed,
                                         std::memory_order_relaxed)) {
    }
}

template<size_t N>
int64_t histogramPercentile(const std::array<uint64_t, N> &counts,
                            const std::array<int64_t, N> &bounds,
                            double quantile,
                            int64_t observedMax) {
    const uint64_t total = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
    if (total == 0) return 0;

    const uint64_t target = static_cast<uint64_t>(
        std::ceil(quantile * static_cast<double>(total)));
    uint64_t cumulative = 0;
    for (size_t i = 0; i < N; ++i) {
        cumulative += counts[i];
        if (cumulative >= target) {
            return i + 1 == N ? observedMax : bounds[i];
        }
    }
    return observedMax;
}
}

// ============================================================================
//  Construction / destruction
// ============================================================================

PropheseeProcessor::PropheseeProcessor(int accumulationTimeUs,
                                       const std::string &filePath,
                                       bool previewEnabled,
                                       PropheseeBiasConfig biasConfig,
                                       PropheseeErcConfig ercConfig)
    : accumulationTimeUs_(accumulationTimeUs)
    , filePath_(filePath)
    , previewEnabled_(previewEnabled)
    , biasConfig_(std::move(biasConfig))
    , ercConfig_(ercConfig) {
    if (filePath_.empty()) {
        cam_ = Metavision::Camera::from_first_available();
    } else {
        cam_ = Metavision::Camera::from_file(filePath_);
    }

    auto &geometry = cam_.geometry();
    width_ = geometry.width();
    height_ = geometry.height();
    Log::info("Prophesee", "Sensor geometry: " + std::to_string(width_) + " x "
              + std::to_string(height_));

    try {
        auto *biases = cam_.biases().get_facility();
        if (biases) {
            auto setBias = [biases](const char *name, const std::optional<int32_t> &value) {
                if (!value) return;

                try {
                    if (!biases->set(name, *value)) {
                        Log::warn("Prophesee", std::string("Could not set ") + name
                                  + "=" + std::to_string(*value));
                        return;
                    }

                    const int readback = biases->get(name);
                    if (readback != *value) {
                        Log::warn("Prophesee", std::string("Bias readback mismatch: ") + name
                                  + " requested=" + std::to_string(*value)
                                  + " actual=" + std::to_string(readback));
                        return;
                    }

                    Log::info("Prophesee", std::string("Set ") + name
                              + "=" + std::to_string(readback));
                } catch (const std::exception &e) {
                    Log::warn("Prophesee", std::string("Could not set ") + name
                              + "=" + std::to_string(*value) + ": " + e.what());
                }
            };

            setBias("bias_diff_on", biasConfig_.diffOn);
            setBias("bias_diff_off", biasConfig_.diffOff);
            setBias("bias_fo", biasConfig_.fo);
            setBias("bias_hpf", biasConfig_.hpf);
            setBias("bias_refr", biasConfig_.refr);
            setBias("bias_diff", biasConfig_.diff);
        } else {
            Log::warn("Prophesee", "Bias facility is not available on this input.");
        }
    } catch (const std::exception &e) {
        Log::warn("Prophesee", std::string("Could not set biases: ") + e.what());
    }

    try {
        auto &erc = cam_.erc_module();
        auto *halErc = erc.get_facility();
        const uint32_t minRate = halErc ? halErc->get_min_supported_cd_event_rate() : 0;
        const uint32_t maxRate = halErc ? halErc->get_max_supported_cd_event_rate() : 0;
        if (ercConfig_.enable) {
            uint32_t targetRate = ercConfig_.eventRate;
            if (halErc && maxRate > 0 && targetRate > maxRate) {
                Log::warn("Prophesee", "Requested ERC rate " + std::to_string(targetRate)
                          + " exceeds max supported " + std::to_string(maxRate)
                          + "; clamping to max.");
                targetRate = maxRate;
            }
            if (halErc && minRate > 0 && targetRate < minRate) {
                Log::warn("Prophesee", "Requested ERC rate " + std::to_string(targetRate)
                          + " is below min supported " + std::to_string(minRate)
                          + "; clamping to min.");
                targetRate = minRate;
            }
            erc.enable(true);
            erc.set_cd_event_rate(targetRate);
            const uint32_t actualRate = erc.get_cd_event_rate();
            const uint32_t actualRateM = (actualRate + 500000u) / 1000000u;
            std::ostringstream oss;
            oss << "ERC enabled at " << actualRateM << "M events/sec"
                << " (requested=" << ercConfig_.eventRate
                << " actual=" << actualRate;
            if (halErc) {
                oss << " min=" << minRate << " max=" << maxRate;
            }
            oss << ")";
            Log::info("Prophesee", oss.str());
        } else {
            erc.enable(false);
            Log::info("Prophesee", "ERC disabled (enabled="
                      + std::to_string(erc.is_enabled() ? 1 : 0) + ")");
        }
    } catch (const std::exception &e) {
        Log::warn("Prophesee", std::string("Could not configure ERC: ") + e.what());
    }

    try {
        auto *triggerIn = cam_.get_device().get_facility<Metavision::I_TriggerIn>();
        if (triggerIn) {
            triggerIn->enable(Metavision::I_TriggerIn::Channel::Main);
            Log::info("Prophesee", "Trigger-in enabled on MAIN channel");
        }
    } catch (const std::exception &e) {
        Log::warn("Prophesee", std::string("Could not enable trigger-in: ") + e.what());
    }

    Log::info("Prophesee", std::string("Preview pipeline: ")
              + (previewEnabled_ ? "enabled (independent lossy worker)" : "disabled"));
}

PropheseeProcessor::~PropheseeProcessor() {
    stop();
}

// ============================================================================
//  Thread management
// ============================================================================

void PropheseeProcessor::start() {
    if (running_.load()) return;

    stopRequested_.store(false);
    pipelineStopRequested_.store(false);
    running_.store(true);
    workerThread_ = std::thread(&PropheseeProcessor::processingLoop, this);
}

void PropheseeProcessor::stop() {
    if (!running_.load()) return;

    stopRequested_.store(true);
    if (workerThread_.joinable()) workerThread_.join();
    running_.store(false);
}

// ============================================================================
//  Thread-safe output accessors
// ============================================================================

bool PropheseeProcessor::getLatestSlice(EventSliceData &out) {
    std::lock_guard<std::mutex> lock(sliceMutex_);
    if (sliceQueue_.empty()) return false;
    out = sliceQueue_.back();
    return true;
}

bool PropheseeProcessor::popSlice(EventSliceData &out) {
    std::lock_guard<std::mutex> lock(sliceMutex_);
    if (sliceQueue_.empty()) return false;

    out = std::move(sliceQueue_.front());
    sliceQueue_.pop_front();
    const uint64_t count = static_cast<uint64_t>(out.eventCount());
    sliceQueueEventCount_.fetch_sub(count, std::memory_order_relaxed);
    sliceQueueBytes_.fetch_sub(count * sizeof(CdEvent), std::memory_order_relaxed);
    return true;
}

size_t PropheseeProcessor::sliceQueueSize() const {
    std::lock_guard<std::mutex> lock(sliceMutex_);
    return sliceQueue_.size();
}

bool PropheseeProcessor::getLatestFrame(CdFrameData &out) {
    if (!newFrameReady_.load()) return false;
    std::lock_guard<std::mutex> lock(frameMutex_);
    out = frameFront_;
    newFrameReady_.store(false);
    return true;
}

// ============================================================================
//  Fixed chunk pool and bounded input queue
// ============================================================================

void PropheseeProcessor::initialiseChunkPool() {
    cdChunkPool_.clear();
    cdChunkPool_.reserve(CD_CHUNK_POOL_SIZE);
    for (size_t i = 0; i < CD_CHUNK_POOL_SIZE; ++i) {
        auto chunk = std::make_shared<CdChunk>();
        chunk->events.reserve(CD_CHUNK_EVENT_CAPACITY);
        cdChunkPool_.push_back(std::move(chunk));
    }
    nextPoolSearchIndex_ = 0;
}

void PropheseeProcessor::initialiseSliceBufferPool() {
    sliceBufferPool_ = std::make_shared<SliceBufferPoolState>();
    sliceBufferPool_->cached.reserve(MAX_CACHED_SLICE_BUFFERS);
    eventBuffer_ = acquireSliceBuffer();
}

std::shared_ptr<CdEventBuffer> PropheseeProcessor::acquireSliceBuffer() {
    const auto state = sliceBufferPool_;
    std::unique_ptr<CdEventBuffer> buffer;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (!state->cached.empty()) {
            buffer = std::move(state->cached.back());
            state->cached.pop_back();
            state->cacheCount.store(state->cached.size(), std::memory_order_relaxed);
            state->reuses.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (!buffer) {
        buffer = std::make_unique<CdEventBuffer>();
        state->allocations.fetch_add(1, std::memory_order_relaxed);
    }
    buffer->clear();
    if (buffer->capacity() < INITIAL_SLICE_EVENT_CAPACITY) {
        buffer->reserve(INITIAL_SLICE_EVENT_CAPACITY);
        slicerBufferGrowthCount_.fetch_add(1, std::memory_order_relaxed);
    }

    return std::shared_ptr<CdEventBuffer>(
        buffer.release(),
        [state](CdEventBuffer *returned) {
            if (!returned) return;
            returned->clear();
            state->releases.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->cached.size() < MAX_CACHED_SLICE_BUFFERS) {
                state->cached.emplace_back(returned);
                const uint64_t cached = static_cast<uint64_t>(state->cached.size());
                state->cacheCount.store(cached, std::memory_order_relaxed);
                updateAtomicMax(state->cachePeak, cached);
            } else {
                state->discards.fetch_add(1, std::memory_order_relaxed);
                delete returned;
            }
        });
}

std::shared_ptr<PropheseeProcessor::CdChunk>
PropheseeProcessor::acquireChunkLocked() {
    for (size_t n = 0; n < cdChunkPool_.size(); ++n) {
        const size_t i = (nextPoolSearchIndex_ + n) % cdChunkPool_.size();
        if (cdChunkPool_[i].use_count() == 1) {
            cdChunkPool_[i]->events.clear();
            nextPoolSearchIndex_ = (i + 1) % cdChunkPool_.size();
            return cdChunkPool_[i];
        }
    }
    return {};
}

void PropheseeProcessor::publishCdQueueStatsLocked() {
    const uint64_t bytes = queuedCdEventCount_ * sizeof(Metavision::EventCD);
    cdQueueChunkCount_.store(static_cast<uint64_t>(queuedCdChunkCount_),
                             std::memory_order_relaxed);
    cdQueueEventCount_.store(queuedCdEventCount_, std::memory_order_relaxed);
    cdQueueBytes_.store(bytes, std::memory_order_relaxed);
    updateAtomicMax(cdQueuePeakBytes_, bytes);
}

void PropheseeProcessor::coalesceAdjacentGapsLocked() {
    if (slicerInputQueue_.size() < 2) return;
    for (auto it = slicerInputQueue_.begin(); it != slicerInputQueue_.end();) {
        auto next = std::next(it);
        if (next == slicerInputQueue_.end()) break;
        if (it->type == SlicerInput::Type::Gap &&
            next->type == SlicerInput::Type::Gap &&
            it->gap.reason == next->gap.reason) {
            it->gap.firstTs = std::min(it->gap.firstTs, next->gap.firstTs);
            it->gap.lastTs = std::max(it->gap.lastTs, next->gap.lastTs);
            it->gap.eventCount += next->gap.eventCount;
            slicerInputQueue_.erase(next);
        } else {
            ++it;
        }
    }
}

void PropheseeProcessor::appendGapAtTailLocked(int64_t firstTs, int64_t lastTs,
                                                uint64_t eventCount,
                                                EventDropReason reason) {
    if (eventCount == 0) return;
    if (!slicerInputQueue_.empty() &&
        slicerInputQueue_.back().type == SlicerInput::Type::Gap &&
        slicerInputQueue_.back().gap.reason == reason) {
        auto &gap = slicerInputQueue_.back().gap;
        gap.firstTs = std::min(gap.firstTs, firstTs);
        gap.lastTs = std::max(gap.lastTs, lastTs);
        gap.eventCount += eventCount;
        return;
    }

    SlicerInput item;
    item.type = SlicerInput::Type::Gap;
    item.gap = {firstTs, lastTs, eventCount, reason};
    slicerInputQueue_.push_back(std::move(item));
}

bool PropheseeProcessor::dropOldestCdChunkLocked(EventDropReason reason) {
    auto it = std::find_if(slicerInputQueue_.begin(), slicerInputQueue_.end(),
                           [](const SlicerInput &item) {
                               return item.type == SlicerInput::Type::CdChunk && item.chunk;
                           });
    if (it == slicerInputQueue_.end()) return false;

    const auto &events = it->chunk->events;
    const uint64_t count = static_cast<uint64_t>(events.size());
    const int64_t firstTs = events.empty() ? 0 : static_cast<int64_t>(events.front().t);
    const int64_t lastTs = events.empty() ? firstTs : static_cast<int64_t>(events.back().t);

    queuedCdChunkCount_--;
    queuedCdEventCount_ -= count;
    it->chunk.reset();
    it->type = SlicerInput::Type::Gap;
    it->gap = {firstTs, lastTs, count, reason};

    cdBatchDropCount_.fetch_add(1, std::memory_order_relaxed);
    cdDroppedEventCount_.fetch_add(count, std::memory_order_relaxed);
    cdQueueShedCount_.fetch_add(1, std::memory_order_relaxed);
    coalesceAdjacentGapsLocked();
    publishCdQueueStatsLocked();
    return true;
}

void PropheseeProcessor::sealFillingChunkLocked() {
    if (!fillingChunk_ || fillingChunk_->events.empty()) return;

    const uint64_t newEvents = static_cast<uint64_t>(fillingChunk_->events.size());
    const uint64_t newBytes = newEvents * sizeof(Metavision::EventCD);
    while ((queuedCdChunkCount_ >= MAX_QUEUED_CD_CHUNKS ||
            queuedCdEventCount_ * sizeof(Metavision::EventCD) + newBytes >
                MAX_CD_QUEUE_BYTES) &&
           dropOldestCdChunkLocked(EventDropReason::CdQueueOverflow)) {
    }

    SlicerInput item;
    item.type = SlicerInput::Type::CdChunk;
    item.chunk = fillingChunk_;
    slicerInputQueue_.push_back(std::move(item));
    ++queuedCdChunkCount_;
    queuedCdEventCount_ += newEvents;

    if (previewEnabled_) {
        while (previewQueue_.size() >= MAX_PREVIEW_CHUNKS) {
            previewQueue_.pop_front();
            previewDropCount_.fetch_add(1, std::memory_order_relaxed);
        }
        previewQueue_.push_back(fillingChunk_);
    }

    fillingChunk_.reset();
    publishCdQueueStatsLocked();
    slicerCv_.notify_one();
    if (previewEnabled_) previewCv_.notify_one();
}

void PropheseeProcessor::publishEventBufferStats() {
    const uint64_t count = eventBuffer_
        ? static_cast<uint64_t>(eventBuffer_->size()) : 0;
    const uint64_t capacity = eventBuffer_
        ? static_cast<uint64_t>(eventBuffer_->capacity()) : 0;
    const uint64_t bytes = count * sizeof(CdEvent);
    eventBufferCount_.store(count, std::memory_order_relaxed);
    eventBufferCapacity_.store(capacity, std::memory_order_relaxed);
    eventBufferBytes_.store(bytes, std::memory_order_relaxed);
    eventBufferCapacityBytes_.store(capacity * sizeof(CdEvent),
                                    std::memory_order_relaxed);
    updateAtomicMax(eventBufferPeakBytes_, bytes);

    int64_t coverageUs = 0;
    if (eventBuffer_ && eventBuffer_->size() >= 2) {
        coverageUs = std::max<int64_t>(0,
            eventBuffer_->back().t - eventBuffer_->front().t);
    }
    eventBufferCoverageUs_.store(coverageUs, std::memory_order_relaxed);
}

// ============================================================================
//  Independent trigger slicer
// ============================================================================

void PropheseeProcessor::slicerLoop() {
#ifdef _WIN32
    if (SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL)) {
        Log::info("Prophesee", "Slicer thread priority set to ABOVE_NORMAL.");
    } else {
        Log::warn("Prophesee", "Could not raise slicer thread priority, error="
                  + std::to_string(GetLastError()));
    }
#endif

    std::vector<CdGap> pendingGaps;
    bool eventOrderBroken = false;
    bool discardActiveSlice = false;

    auto appendPendingGap = [&pendingGaps](int64_t firstTs, int64_t lastTs,
                                            uint64_t eventCount,
                                            EventDropReason reason) {
        if (eventCount == 0 || lastTs < firstTs) return;
        // During a trigger outage there can be thousands of CD chunks. Keep a
        // single descriptor for consecutive drops instead of growing another
        // unbounded container while the event payload itself is being shed.
        if (!pendingGaps.empty() && pendingGaps.back().reason == reason &&
            firstTs >= pendingGaps.back().firstTs) {
            auto &gap = pendingGaps.back();
            gap.lastTs = std::max(gap.lastTs, lastTs);
            gap.eventCount += eventCount;
            return;
        }
        pendingGaps.push_back({firstTs, lastTs, eventCount, reason});
    };

    while (!pipelineStopRequested_.load()) {
        SlicerInput input;
        {
            std::unique_lock<std::mutex> lock(inputMutex_);
            slicerCv_.wait(lock, [this] {
                return pipelineStopRequested_.load() || !slicerInputQueue_.empty();
            });
            if (pipelineStopRequested_.load()) break;

            input = std::move(slicerInputQueue_.front());
            slicerInputQueue_.pop_front();
            if (input.type == SlicerInput::Type::CdChunk && input.chunk) {
                --queuedCdChunkCount_;
                queuedCdEventCount_ -= input.chunk->events.size();
                publishCdQueueStatsLocked();
            }
        }

        if (input.type == SlicerInput::Type::CdChunk && input.chunk) {
            if (triggerActive_) {
                const auto &events = input.chunk->events;
                if (events.empty()) continue;

                const uint64_t bufferedEvents = static_cast<uint64_t>(eventBuffer_->size());
                const uint64_t incomingEvents = static_cast<uint64_t>(events.size());
                const uint64_t projectedBytes =
                    (bufferedEvents + incomingEvents) * sizeof(CdEvent);
                const int64_t newestTs = static_cast<int64_t>(events.back().t);
                const int64_t coverageUs = std::max<int64_t>(0, newestTs - lastTriggerTs_);
                const bool coverageExceeded =
                    coverageUs >= MAX_ACTIVE_SLICE_COVERAGE_US;
                const bool bytesExceeded = projectedBytes > MAX_ACTIVE_SLICE_BYTES;

                if (discardActiveSlice || coverageExceeded || bytesExceeded) {
                    int64_t firstDroppedTs = static_cast<int64_t>(events.front().t);
                    uint64_t droppedEvents = incomingEvents;
                    if (!discardActiveSlice) {
                        if (!eventBuffer_->empty()) {
                            firstDroppedTs = std::min<int64_t>(
                                firstDroppedTs, eventBuffer_->front().t);
                            droppedEvents += bufferedEvents;
                            eventBuffer_->clear();
                        }
                        discardActiveSlice = true;
                        activeSliceDiscarding_.store(true, std::memory_order_relaxed);
                        activeSliceTimeoutCount_.fetch_add(1, std::memory_order_relaxed);
                        Log::warn("Prophesee", "Active event slice exceeded its bound: coverage="
                                  + std::to_string(coverageUs) + " us, projected_bytes="
                                  + std::to_string(projectedBytes)
                                  + ". Dropping CD events until the next trigger.");
                    }

                    firstDroppedTs = std::max<int64_t>(firstDroppedTs, lastTriggerTs_ + 1);
                    appendPendingGap(firstDroppedTs, newestTs, droppedEvents,
                                     EventDropReason::TriggerTimeout);
                    cdDroppedEventCount_.fetch_add(droppedEvents, std::memory_order_relaxed);
                    activeSliceTimeoutDroppedEvents_.fetch_add(
                        droppedEvents, std::memory_order_relaxed);
                    publishEventBufferStats();
                    continue;
                }

                if (!eventBuffer_->empty() && !events.empty() &&
                    static_cast<int64_t>(events.front().t) < eventBuffer_->back().t) {
                    eventOrderBroken = true;
                }

                const int64_t copyStartUs = steadyNowUs();
                const size_t requiredCapacity = eventBuffer_->size() + events.size();
                if (requiredCapacity > eventBuffer_->capacity()) {
                    const size_t maxActiveEvents = static_cast<size_t>(
                        MAX_ACTIVE_SLICE_BYTES / sizeof(CdEvent));
                    const size_t geometricCapacity = std::min(
                        maxActiveEvents,
                        eventBuffer_->capacity() + eventBuffer_->capacity() / 2);
                    const size_t newCapacity = std::max({
                        requiredCapacity,
                        geometricCapacity,
                        INITIAL_SLICE_EVENT_CAPACITY
                    });
                    eventBuffer_->reserve(newCapacity);
                    slicerBufferGrowthCount_.fetch_add(1, std::memory_order_relaxed);
                }
                eventBuffer_->insert(eventBuffer_->end(), events.begin(), events.end());
                const int64_t copyDurationUs = steadyNowUs() - copyStartUs;
                slicerCopiedChunkCount_.fetch_add(1, std::memory_order_relaxed);
                slicerCopiedEventCount_.fetch_add(
                    static_cast<uint64_t>(events.size()), std::memory_order_relaxed);
                slicerCopyDurationTotalUs_.fetch_add(
                    static_cast<uint64_t>(std::max<int64_t>(0, copyDurationUs)),
                    std::memory_order_relaxed);
                updateAtomicMax(slicerCopyDurationWindowMaxUs_, copyDurationUs);
                publishEventBufferStats();
            }
            continue;
        }

        if (input.type == SlicerInput::Type::Gap) {
            pendingGaps.push_back(input.gap);
            continue;
        }

        if (input.type != SlicerInput::Type::Trigger) continue;
        const TriggerMarker marker = input.trigger;

        if (!triggerActive_) {
            triggerActive_ = true;
            lastTriggerTs_ = marker.timestampUs;
            lastTriggerHostReceiptUs_ = marker.hostReceiptUs;

            eventBuffer_->erase(
                std::remove_if(eventBuffer_->begin(), eventBuffer_->end(),
                               [&marker](const CdEvent &event) {
                                   return event.t <= marker.timestampUs;
                               }),
                eventBuffer_->end());
            pendingGaps.erase(
                std::remove_if(pendingGaps.begin(), pendingGaps.end(),
                               [&marker](const CdGap &gap) {
                                   return gap.lastTs <= marker.timestampUs;
                               }),
                pendingGaps.end());
            publishEventBufferStats();
            continue;
        }

        if (eventOrderBroken) {
            std::stable_sort(eventBuffer_->begin(), eventBuffer_->end(),
                             [](const CdEvent &a, const CdEvent &b) {
                                 return a.t < b.t;
                             });
            eventOrderBroken = false;
        }

        const auto first = std::upper_bound(
            eventBuffer_->begin(), eventBuffer_->end(), lastTriggerTs_,
            [](int64_t ts, const CdEvent &event) { return ts < event.t; });
        const auto after = std::upper_bound(
            first, eventBuffer_->end(), marker.timestampUs,
            [](int64_t ts, const CdEvent &event) { return ts < event.t; });

        EventSliceData slice;
        std::shared_ptr<CdEventBuffer> sliceEvents;
        if (first == eventBuffer_->begin() && after == eventBuffer_->end()) {
            // The common path transfers ownership without copying. The next
            // active buffer comes from the recycle pool whenever downstream
            // has released one.
            sliceEvents = std::move(eventBuffer_);
            eventBuffer_ = acquireSliceBuffer();
        } else {
            sliceEvents = acquireSliceBuffer();
            sliceEvents->assign(std::make_move_iterator(first),
                                std::make_move_iterator(after));
            // Retain the active buffer's allocation. Erasing the consumed
            // prefix moves only the events that arrived after this trigger.
            eventBuffer_->erase(eventBuffer_->begin(), after);
        }

        slice.startTs = lastTriggerTs_;
        slice.endTs = marker.timestampUs;
        slice.triggerStartSeq = marker.sequence - 1;
        slice.triggerEndSeq = marker.sequence;
        slice.triggerStartHostReceiptUs = lastTriggerHostReceiptUs_;
        slice.triggerEndHostReceiptUs = marker.hostReceiptUs;
        slice.savedEventCount = static_cast<uint64_t>(sliceEvents->size());
        slice.complete = true;
        slice.dropReason = EventDropReason::None;

        for (auto it = pendingGaps.begin(); it != pendingGaps.end();) {
            if (it->lastTs <= lastTriggerTs_) {
                it = pendingGaps.erase(it);
                continue;
            }
            if (it->firstTs <= marker.timestampUs) {
                slice.complete = false;
                slice.droppedEventCount += it->eventCount;
                if (slice.dropReason == EventDropReason::None) {
                    slice.dropReason = it->reason;
                }
                if (it->lastTs <= marker.timestampUs) {
                    it = pendingGaps.erase(it);
                } else {
                    it->firstTs = marker.timestampUs + 1;
                    it->eventCount = 0;
                    ++it;
                }
            } else {
                ++it;
            }
        }

        slice.inputEventCount = slice.savedEventCount + slice.droppedEventCount;
        slice.valid = true;
        slice.sliceSeq = slicesProduced_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (!slice.complete) {
            incompleteSlicesProduced_.fetch_add(1, std::memory_order_relaxed);
        } else if (!sliceEvents->empty()) {
            // Downstream consumers only read event data. Share this immutable
            // buffer across Sync front/queue copies and Recorder tasks.
            slice.events = std::move(sliceEvents);
        }

        const uint64_t queuedEvents = static_cast<uint64_t>(slice.eventCount());
        {
            std::lock_guard<std::mutex> lock(sliceMutex_);
            if (sliceQueue_.size() >= MAX_SLICE_QUEUE) {
                const uint64_t droppedEvents = static_cast<uint64_t>(
                    sliceQueue_.front().eventCount());
                sliceQueueEventCount_.fetch_sub(droppedEvents, std::memory_order_relaxed);
                sliceQueueBytes_.fetch_sub(droppedEvents * sizeof(CdEvent),
                                           std::memory_order_relaxed);
                sliceQueue_.pop_front();
                sliceQueueDropCount_.fetch_add(1, std::memory_order_relaxed);
            }
            sliceQueue_.push_back(std::move(slice));
            sliceQueueEventCount_.fetch_add(queuedEvents, std::memory_order_relaxed);
            const uint64_t newBytes = sliceQueueBytes_.fetch_add(
                queuedEvents * sizeof(CdEvent), std::memory_order_relaxed)
                + queuedEvents * sizeof(CdEvent);
            updateAtomicMax(sliceQueuePeakBytes_, newBytes);
        }

        lastTriggerTs_ = marker.timestampUs;
        lastTriggerHostReceiptUs_ = marker.hostReceiptUs;
        discardActiveSlice = false;
        activeSliceDiscarding_.store(false, std::memory_order_relaxed);
        publishEventBufferStats();
    }
}

// ============================================================================
//  Independent lossy display path
// ============================================================================

void PropheseeProcessor::previewLoop() {
#ifdef _WIN32
    if (!SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)) {
        Log::warn("Prophesee", "Could not lower preview thread priority, error="
                  + std::to_string(GetLastError()));
    }
#endif

    while (!pipelineStopRequested_.load()) {
        std::shared_ptr<CdChunk> chunk;
        {
            std::unique_lock<std::mutex> lock(inputMutex_);
            previewCv_.wait(lock, [this] {
                return pipelineStopRequested_.load() || !previewQueue_.empty();
            });
            if (pipelineStopRequested_.load()) break;

            // Always consume the newest preview chunk. Older preview chunks
            // have no value for a live dashboard and may be discarded safely.
            while (previewQueue_.size() > 1) {
                previewQueue_.pop_front();
                previewDropCount_.fetch_add(1, std::memory_order_relaxed);
            }
            chunk = std::move(previewQueue_.front());
            previewQueue_.pop_front();
        }

        if (frameGenerator_ && chunk && !chunk->events.empty()) {
            frameGenerator_->process_events(chunk->events.data(),
                                            chunk->events.data() + chunk->events.size());
        }
    }
}

// ============================================================================
//  Camera callbacks, monitoring and lifecycle
// ============================================================================

void PropheseeProcessor::processingLoop() {
    initialiseChunkPool();
    initialiseSliceBufferPool();

    if (previewEnabled_) {
        frameGenerator_ = std::make_unique<Metavision::PeriodicFrameGenerationAlgorithm>(
            width_, height_, accumulationTimeUs_, 30);
        frameGenerator_->set_output_callback(
            [this](Metavision::timestamp ts, cv::Mat &frame) {
                CdFrameData output;
                output.width = static_cast<uint32_t>(frame.cols);
                output.height = static_cast<uint32_t>(frame.rows);
                output.ts = ts;
                const size_t bytes = frame.total() * frame.elemSize();
                output.frameData.resize(bytes);
                std::memcpy(output.frameData.data(), frame.data, bytes);
                output.valid = true;
                std::lock_guard<std::mutex> lock(frameMutex_);
                frameFront_ = std::move(output);
                newFrameReady_.store(true);
            });
    }

    slicerThread_ = std::thread(&PropheseeProcessor::slicerLoop, this);
    if (previewEnabled_) {
        previewThread_ = std::thread(&PropheseeProcessor::previewLoop, this);
    }

    cam_.cd().add_callback(
        [this](const Metavision::EventCD *begin,
               const Metavision::EventCD *end) {
#ifdef _WIN32
            thread_local bool priorityAttempted = false;
            if (!priorityAttempted) {
                priorityAttempted = true;
                callbackPriorityAttempts_.fetch_add(1, std::memory_order_relaxed);
                if (SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL)) {
                    callbackPrioritySuccesses_.fetch_add(1, std::memory_order_relaxed);
                }
            }
#endif
            const int64_t callbackStartUs = steadyNowUs();
            const int64_t callbackHostReceiptUs = callbackStartUs;
            const uint64_t batchEventCount = static_cast<uint64_t>(end - begin);
            bool droppedThisCallback = false;

            if (batchEventCount > 0) {
                const int64_t firstTs = static_cast<int64_t>(begin->t);
                const int64_t lastTs = static_cast<int64_t>((end - 1)->t);
                latestCdFirstTs_.store(firstTs, std::memory_order_relaxed);
                latestCdLastTs_.store(lastTs, std::memory_order_relaxed);

                std::lock_guard<std::mutex> lock(inputMutex_);
                const Metavision::EventCD *cursor = begin;
                while (cursor != end) {
                    if (!fillingChunk_) {
                        fillingChunk_ = acquireChunkLocked();
                        while (!fillingChunk_ &&
                               dropOldestCdChunkLocked(EventDropReason::CdQueueOverflow)) {
                            fillingChunk_ = acquireChunkLocked();
                        }
                    }

                    if (!fillingChunk_) {
                        const uint64_t dropped = static_cast<uint64_t>(end - cursor);
                        appendGapAtTailLocked(static_cast<int64_t>(cursor->t), lastTs,
                                              dropped,
                                              EventDropReason::ChunkPoolExhausted);
                        cdDroppedEventCount_.fetch_add(dropped, std::memory_order_relaxed);
                        droppedThisCallback = true;
                        break;
                    }

                    const size_t available = CD_CHUNK_EVENT_CAPACITY
                                           - fillingChunk_->events.size();
                    const size_t take = std::min<size_t>(
                        available, static_cast<size_t>(end - cursor));
                    fillingChunk_->events.insert(fillingChunk_->events.end(),
                                                 cursor, cursor + take);
                    cursor += take;
                    if (fillingChunk_->events.size() >= CD_CHUNK_EVENT_CAPACITY) {
                        sealFillingChunkLocked();
                    }
                }

                if (!sourceLagBaselineReady_) {
                    sourceLagBaselineReady_ = true;
                    sourceLagBaseHostReceiptUs_ = callbackHostReceiptUs;
                    sourceLagBaseEventTs_ = lastTs;
                }
                sourceLagGrowthUs_.store(
                    (callbackHostReceiptUs - sourceLagBaseHostReceiptUs_)
                    - (lastTs - sourceLagBaseEventTs_),
                    std::memory_order_relaxed);
            }

            if (droppedThisCallback) {
                cdBatchDropCount_.fetch_add(1, std::memory_order_relaxed);
                slicerCv_.notify_one();
            }
            cdBatchCount_.fetch_add(1, std::memory_order_relaxed);
            cdEventCount_.fetch_add(batchEventCount, std::memory_order_relaxed);
            latestCdHostReceiptUs_.store(callbackHostReceiptUs, std::memory_order_relaxed);

            const int64_t durationUs = steadyNowUs() - callbackStartUs;
            latestCdCallbackDurationUs_.store(durationUs, std::memory_order_relaxed);
            cdCallbackDurationTotalUs_.fetch_add(
                static_cast<uint64_t>(std::max<int64_t>(0, durationUs)),
                std::memory_order_relaxed);
            updateAtomicMax(cdCallbackDurationWindowMaxUs_, durationUs);
            for (size_t i = 0; i < CALLBACK_DURATION_BOUNDS_US.size(); ++i) {
                if (durationUs <= CALLBACK_DURATION_BOUNDS_US[i]) {
                    cdCallbackDurationHistogram_[i].fetch_add(1,
                                                              std::memory_order_relaxed);
                    break;
                }
            }
        });

    cam_.ext_trigger().add_callback(
        [this](const Metavision::EventExtTrigger *begin,
               const Metavision::EventExtTrigger *end) {
#ifdef _WIN32
            thread_local bool priorityAttempted = false;
            if (!priorityAttempted) {
                priorityAttempted = true;
                callbackPriorityAttempts_.fetch_add(1, std::memory_order_relaxed);
                if (SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL)) {
                    callbackPrioritySuccesses_.fetch_add(1, std::memory_order_relaxed);
                }
            }
#endif
            const int64_t callbackStartUs = steadyNowUs();
            for (auto it = begin; it != end; ++it) {
                if (it->p != 1) continue;

                const int64_t timestampUs = static_cast<int64_t>(it->t);
                const int64_t hostReceiptUs = steadyNowUs();
                uint64_t acceptedSeq = 0;
                bool firstTrigger = false;

                {
                    std::lock_guard<std::mutex> lock(inputMutex_);
                    if (producerTriggerActive_ &&
                        timestampUs - producerLastTriggerTs_ < MIN_TRIGGER_INTERVAL_US) {
                        trigRejected_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }

                    firstTrigger = !producerTriggerActive_;
                    if (producerTriggerActive_) {
                        const int64_t intervalUs = timestampUs - producerLastTriggerTs_;
                        const uint64_t periods = static_cast<uint64_t>(std::max<int64_t>(
                            1, std::llround(static_cast<double>(intervalUs) /
                                            EXPECTED_TRIGGER_INTERVAL_US)));
                        latestTriggerIntervalUs_.store(intervalUs,
                                                       std::memory_order_relaxed);
                        latestTriggerEstimatedPeriods_.store(periods,
                                                              std::memory_order_relaxed);
                        if (periods > 1) {
                            triggerGapCount_.fetch_add(1, std::memory_order_relaxed);
                        }
                    }

                    acceptedSeq = trigAccepted_.fetch_add(1,
                                                          std::memory_order_relaxed) + 1;
                    producerTriggerActive_ = true;
                    producerLastTriggerTs_ = timestampUs;
                    latestTriggerTs_.store(timestampUs, std::memory_order_relaxed);
                    latestTriggerHostReceiptUs_.store(hostReceiptUs,
                                                       std::memory_order_relaxed);

                    // Seal all CD data received before this marker. The marker
                    // itself is tiny and is never removed by CD shedding.
                    sealFillingChunkLocked();
                    SlicerInput markerInput;
                    markerInput.type = SlicerInput::Type::Trigger;
                    markerInput.trigger = {timestampUs, hostReceiptUs, acceptedSeq};
                    slicerInputQueue_.push_back(std::move(markerInput));
                }
                slicerCv_.notify_one();

                if (firstTrigger) {
                    Log::info("Prophesee", "First trigger at "
                              + std::to_string(timestampUs) + " us");
                }
            }
            const int64_t durationUs = steadyNowUs() - callbackStartUs;
            latestTriggerCallbackDurationUs_.store(durationUs,
                                                    std::memory_order_relaxed);
            updateAtomicMax(triggerCallbackWindowMaxUs_, durationUs);
        });

    cam_.start();
    Log::info("Prophesee", "Camera streaming started.");

    auto monitorStart = std::chrono::steady_clock::now();
    constexpr double MONITOR_INTERVAL_SEC = 5.0;
    uint64_t previousBatchCount = cdBatchCount_.load();
    uint64_t previousEventCount = cdEventCount_.load();
    uint64_t previousSliceCount = slicesProduced_.load();
    uint64_t previousAcceptedTriggers = trigAccepted_.load();
    uint64_t previousRejectedTriggers = trigRejected_.load();
    uint64_t previousTriggerGaps = triggerGapCount_.load();
    uint64_t previousSliceDrops = sliceQueueDropCount_.load();
    uint64_t previousCdSheds = cdQueueShedCount_.load();
    uint64_t previousDroppedEvents = cdDroppedEventCount_.load();
    uint64_t previousIncompleteSlices = incompleteSlicesProduced_.load();
    uint64_t previousPreviewDrops = previewDropCount_.load();
    uint64_t previousSlicerCopiedChunks = slicerCopiedChunkCount_.load();
    uint64_t previousSlicerCopiedEvents = slicerCopiedEventCount_.load();
    uint64_t previousSlicerCopyDurationUs = slicerCopyDurationTotalUs_.load();
    uint64_t previousSlicerBufferGrowths = slicerBufferGrowthCount_.load();
    uint64_t previousActiveSliceTimeouts = activeSliceTimeoutCount_.load();
    uint64_t previousActiveSliceTimeoutDroppedEvents =
        activeSliceTimeoutDroppedEvents_.load();
    uint64_t previousCallbackDurationTotalUs = cdCallbackDurationTotalUs_.load();
    std::array<uint64_t, CALLBACK_DURATION_BOUNDS_US.size()> previousHistogram{};
    for (size_t i = 0; i < previousHistogram.size(); ++i) {
        previousHistogram[i] = cdCallbackDurationHistogram_[i].load();
    }

    while (!stopRequested_.load() && cam_.is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - monitorStart).count();
        if (elapsed < MONITOR_INTERVAL_SEC) continue;

        const uint64_t batchCount = cdBatchCount_.load();
        const uint64_t eventCount = cdEventCount_.load();
        const uint64_t sliceCount = slicesProduced_.load();
        const uint64_t acceptedTriggers = trigAccepted_.load();
        const uint64_t rejectedTriggers = trigRejected_.load();
        const uint64_t triggerGaps = triggerGapCount_.load();
        const uint64_t sliceDrops = sliceQueueDropCount_.load();
        const uint64_t cdSheds = cdQueueShedCount_.load();
        const uint64_t droppedEvents = cdDroppedEventCount_.load();
        const uint64_t incompleteSlices = incompleteSlicesProduced_.load();
        const uint64_t previewDrops = previewDropCount_.load();
        const uint64_t slicerCopiedChunks = slicerCopiedChunkCount_.load();
        const uint64_t slicerCopiedEvents = slicerCopiedEventCount_.load();
        const uint64_t slicerCopyDurationUs = slicerCopyDurationTotalUs_.load();
        const uint64_t slicerBufferGrowths = slicerBufferGrowthCount_.load();
        const uint64_t activeSliceTimeouts = activeSliceTimeoutCount_.load();
        const uint64_t activeSliceTimeoutDroppedEvents =
            activeSliceTimeoutDroppedEvents_.load();
        const uint64_t callbackDurationTotalUs = cdCallbackDurationTotalUs_.load();
        const uint64_t sliceBufferAllocations =
            sliceBufferPool_->allocations.load(std::memory_order_relaxed);
        const uint64_t sliceBufferReuses =
            sliceBufferPool_->reuses.load(std::memory_order_relaxed);
        const uint64_t sliceBufferReleases =
            sliceBufferPool_->releases.load(std::memory_order_relaxed);

        const uint64_t windowBatches = batchCount - previousBatchCount;
        const uint64_t windowEvents = eventCount - previousEventCount;
        const uint64_t windowSlices = sliceCount - previousSliceCount;
        const uint64_t windowTriggers = acceptedTriggers - previousAcceptedTriggers;
        const uint64_t windowRejected = rejectedTriggers - previousRejectedTriggers;
        const uint64_t windowTriggerGaps = triggerGaps - previousTriggerGaps;
        const uint64_t windowSliceDrops = sliceDrops - previousSliceDrops;
        const uint64_t windowCdSheds = cdSheds - previousCdSheds;
        const uint64_t windowDroppedEvents = droppedEvents - previousDroppedEvents;
        const uint64_t windowIncomplete = incompleteSlices - previousIncompleteSlices;
        const uint64_t windowPreviewDrops = previewDrops - previousPreviewDrops;
        const uint64_t windowSlicerCopiedChunks = slicerCopiedChunks
                                               - previousSlicerCopiedChunks;
        const uint64_t windowSlicerCopiedEvents = slicerCopiedEvents
                                               - previousSlicerCopiedEvents;
        const uint64_t windowSlicerCopyUs = slicerCopyDurationUs
                                          - previousSlicerCopyDurationUs;
        const uint64_t windowSlicerBufferGrowths = slicerBufferGrowths
                                                 - previousSlicerBufferGrowths;
        const uint64_t windowActiveSliceTimeouts = activeSliceTimeouts
                                                 - previousActiveSliceTimeouts;
        const uint64_t windowActiveSliceTimeoutDroppedEvents =
            activeSliceTimeoutDroppedEvents - previousActiveSliceTimeoutDroppedEvents;
        const uint64_t windowCallbackUs = callbackDurationTotalUs
                                        - previousCallbackDurationTotalUs;

        evsFps_.store(windowSlices / elapsed);
        eventRate_.store(windowEvents / elapsed);

        std::array<uint64_t, CALLBACK_DURATION_BOUNDS_US.size()> histogramDelta{};
        for (size_t i = 0; i < histogramDelta.size(); ++i) {
            const uint64_t current = cdCallbackDurationHistogram_[i].load();
            histogramDelta[i] = current - previousHistogram[i];
            previousHistogram[i] = current;
        }
        const int64_t callbackMaxUs = cdCallbackDurationWindowMaxUs_.exchange(0);
        const int64_t triggerCallbackMaxUs = triggerCallbackWindowMaxUs_.exchange(0);
        const int64_t slicerCopyMaxUs = slicerCopyDurationWindowMaxUs_.exchange(0);
        const double callbackAverageUs = windowBatches == 0 ? 0.0
            : static_cast<double>(windowCallbackUs) / windowBatches;
        const double slicerCopyAverageUs = windowSlicerCopiedChunks == 0 ? 0.0
            : static_cast<double>(windowSlicerCopyUs) / windowSlicerCopiedChunks;
        const int64_t callbackP95Us = histogramPercentile(
            histogramDelta, CALLBACK_DURATION_BOUNDS_US, 0.95, callbackMaxUs);
        const int64_t callbackP99Us = histogramPercentile(
            histogramDelta, CALLBACK_DURATION_BOUNDS_US, 0.99, callbackMaxUs);

        const int64_t sourceLagUs = sourceLagGrowthUs_.load();
        const double sourceLagFrames = static_cast<double>(sourceLagUs)
                                     / EXPECTED_TRIGGER_INTERVAL_US;
        std::string lagLevel = "NORMAL";
        if (sourceLagUs > 5 * EXPECTED_TRIGGER_INTERVAL_US ||
            windowCdSheds > 0 || windowSliceDrops > 0 ||
            windowActiveSliceTimeouts > 0) {
            lagLevel = "OVERLOAD";
        } else if (sourceLagUs > 2 * EXPECTED_TRIGGER_INTERVAL_US) {
            lagLevel = "WARNING";
        } else if (sourceLagUs >= EXPECTED_TRIGGER_INTERVAL_US) {
            lagLevel = "TRANSITION";
        }

#if 0
        // Detailed pressure-test dashboard retained for diagnostics, but not
        // compiled into the stable capture log path.
        Log::LogBlock block("Event Source Monitor");
        block.section("CD callback")
             .kv("Batches total/window", std::to_string(batchCount) + "/"
                                            + std::to_string(windowBatches))
             .kvf("Batch rate", windowBatches / elapsed, 1, " /s")
             .kv("Events total/window", std::to_string(eventCount) + "/"
                                           + std::to_string(windowEvents))
             .kvf("Events per batch", windowBatches == 0 ? 0.0
                    : static_cast<double>(windowEvents) / windowBatches, 1)
             .kvf("Event rate", eventRate_.load() / 1e6, 3, " Mev/s")
             .kv("Latest ts range", std::to_string(latestCdFirstTs_.load()) + ".."
                                      + std::to_string(latestCdLastTs_.load()) + " us")
             .kvf("Callback avg", callbackAverageUs, 1, " us")
             .kv("Callback p95/p99", std::to_string(callbackP95Us) + "/"
                                          + std::to_string(callbackP99Us) + " us")
             .kv("Callback latest/max", std::to_string(latestCdCallbackDurationUs_.load())
                                            + "/" + std::to_string(callbackMaxUs) + " us")
             .section("Source/trigger")
             .kv("Lag level", lagLevel)
             .kv("SDK/callback lag", std::to_string(sourceLagUs) + " us ("
                                      + std::to_string(sourceLagFrames) + " frames)")
             .kv("Triggers total/window", std::to_string(acceptedTriggers) + "/"
                                              + std::to_string(windowTriggers))
             .kv("Rejected total/window", std::to_string(rejectedTriggers) + "/"
                                             + std::to_string(windowRejected))
             .kv("Latest trigger ts", latestTriggerTs_.load(), " us")
             .kv("Interval/periods", std::to_string(latestTriggerIntervalUs_.load())
                                        + " us / "
                                        + std::to_string(latestTriggerEstimatedPeriods_.load()))
             .kv("Trigger callback last/max",
                 std::to_string(latestTriggerCallbackDurationUs_.load()) + "/"
                 + std::to_string(triggerCallbackMaxUs) + " us")
             .kv("Trigger gaps total/window", std::to_string(triggerGaps) + "/"
                                                 + std::to_string(windowTriggerGaps))
             .section("Bounded pipeline")
             .kv("CD queue chunks/events", std::to_string(cdQueueChunkCount_.load())
                                              + "/" + std::to_string(cdQueueEventCount_.load()))
             .kv("CD queue bytes/peak", std::to_string(cdQueueBytes_.load()) + "/"
                                           + std::to_string(cdQueuePeakBytes_.load()))
             .kv("CD sheds total/window", std::to_string(cdSheds) + "/"
                                           + std::to_string(windowCdSheds))
             .kv("CD dropped ev window", windowDroppedEvents)
             .kv("Slicer copied chunks/ev", std::to_string(windowSlicerCopiedChunks)
                                               + "/"
                                               + std::to_string(windowSlicerCopiedEvents))
             .kvf("Slicer bulk-copy rate", windowSlicerCopiedEvents / elapsed / 1e6,
                  3, " Mev/s")
             .kv("Slicer copy avg/max", std::to_string(
                    static_cast<int64_t>(std::llround(slicerCopyAverageUs))) + "/"
                    + std::to_string(slicerCopyMaxUs) + " us")
             .kvf("Slicer copy CPU", windowSlicerCopyUs / (elapsed * 1e6) * 100.0,
                  2, " %")
             .kv("Slicer buffer growths", windowSlicerBufferGrowths)
             .kv("Slice buffers alloc/reuse", std::to_string(sliceBufferAllocations)
                                                  + "/"
                                                  + std::to_string(sliceBufferReuses))
             .kv("Slice buffers released", sliceBufferReleases)
             .kv("Slice buffer cache", std::to_string(
                    sliceBufferPool_->cacheCount.load(std::memory_order_relaxed))
                    + "/" + std::to_string(
                    sliceBufferPool_->cachePeak.load(std::memory_order_relaxed)))
             .kv("Slicer buffer events", eventBufferCount_.load())
             .kv("Slicer buffer coverage", eventBufferCoverageUs_.load(), " us")
             .kv("Slicer bytes/peak", std::to_string(eventBufferBytes_.load()) + "/"
                                        + std::to_string(eventBufferPeakBytes_.load()))
             .kv("Active slice shedding", activeSliceDiscarding_.load() ? "yes" : "no")
             .kv("Active timeouts total/window", std::to_string(activeSliceTimeouts)
                                                   + "/"
                                                   + std::to_string(windowActiveSliceTimeouts))
             .kv("Active timeout drop window", windowActiveSliceTimeoutDroppedEvents)
             .kv("Slices total/window", std::to_string(sliceCount) + "/"
                                          + std::to_string(windowSlices))
             .kv("Incomplete total/window", std::to_string(incompleteSlices) + "/"
                                              + std::to_string(windowIncomplete))
             .kv("Slice queue slices", sliceQueueSize())
             .kv("Slice bytes/peak", std::to_string(sliceQueueBytes_.load()) + "/"
                                        + std::to_string(sliceQueuePeakBytes_.load()))
             .kv("Slice drops total/window", std::to_string(sliceDrops) + "/"
                                              + std::to_string(windowSliceDrops))
             .kv("Preview drops total/window", std::to_string(previewDrops) + "/"
                                                + std::to_string(windowPreviewDrops))
             .kv("Callback priority ok/try", std::to_string(
                    callbackPrioritySuccesses_.load(std::memory_order_relaxed))
                    + "/" + std::to_string(
                    callbackPriorityAttempts_.load(std::memory_order_relaxed)));
#endif
        if (lagLevel == "OVERLOAD") {
            Log::warn("Prophesee", "Event overload: lag="
                      + std::to_string(sourceLagUs) + " us, cd_sheds_window="
                      + std::to_string(windowCdSheds) + ", slice_drops_window="
                      + std::to_string(windowSliceDrops) + ".");
        } else if (lagLevel == "WARNING") {
            Log::warn("Prophesee", "Event source lag warning: "
                      + std::to_string(sourceLagUs) + " us ("
                      + std::to_string(sourceLagFrames) + " frames).");
        }
        if (windowTriggerGaps > 0) {
            Log::warn("Prophesee", "Observed " + std::to_string(windowTriggerGaps)
                      + " trigger interval(s) spanning multiple expected periods.");
        }

        previousBatchCount = batchCount;
        previousEventCount = eventCount;
        previousSliceCount = sliceCount;
        previousAcceptedTriggers = acceptedTriggers;
        previousRejectedTriggers = rejectedTriggers;
        previousTriggerGaps = triggerGaps;
        previousSliceDrops = sliceDrops;
        previousCdSheds = cdSheds;
        previousDroppedEvents = droppedEvents;
        previousIncompleteSlices = incompleteSlices;
        previousPreviewDrops = previewDrops;
        previousSlicerCopiedChunks = slicerCopiedChunks;
        previousSlicerCopiedEvents = slicerCopiedEvents;
        previousSlicerCopyDurationUs = slicerCopyDurationUs;
        previousSlicerBufferGrowths = slicerBufferGrowths;
        previousActiveSliceTimeouts = activeSliceTimeouts;
        previousActiveSliceTimeoutDroppedEvents = activeSliceTimeoutDroppedEvents;
        previousCallbackDurationTotalUs = callbackDurationTotalUs;
        monitorStart = now;
    }

    cam_.stop();
    pipelineStopRequested_.store(true);
    slicerCv_.notify_all();
    previewCv_.notify_all();
    if (slicerThread_.joinable()) slicerThread_.join();
    if (previewThread_.joinable()) previewThread_.join();
    frameGenerator_.reset();

    {
        std::lock_guard<std::mutex> lock(inputMutex_);
        fillingChunk_.reset();
        slicerInputQueue_.clear();
        previewQueue_.clear();
        queuedCdChunkCount_ = 0;
        queuedCdEventCount_ = 0;
        publishCdQueueStatsLocked();
    }

    Log::info("Prophesee", "Final event diagnostics: cd_batches="
              + std::to_string(cdBatchCount_.load())
              + " cd_events=" + std::to_string(cdEventCount_.load())
              + " cd_sheds=" + std::to_string(cdQueueShedCount_.load())
              + " cd_dropped_events=" + std::to_string(cdDroppedEventCount_.load())
              + " triggers_accepted=" + std::to_string(trigAccepted_.load())
              + " triggers_rejected=" + std::to_string(trigRejected_.load())
              + " trigger_gaps=" + std::to_string(triggerGapCount_.load())
              + " slices=" + std::to_string(slicesProduced_.load())
              + " incomplete_slices=" + std::to_string(incompleteSlicesProduced_.load())
              + " slice_queue_drops=" + std::to_string(sliceQueueDropCount_.load())
              + " preview_drops=" + std::to_string(previewDropCount_.load())
              + " slicer_copied_chunks=" + std::to_string(slicerCopiedChunkCount_.load())
              + " slicer_copied_events=" + std::to_string(slicerCopiedEventCount_.load())
              + " slicer_copy_us=" + std::to_string(slicerCopyDurationTotalUs_.load())
              + " slicer_buffer_growths=" + std::to_string(slicerBufferGrowthCount_.load())
              + " active_slice_timeouts=" + std::to_string(activeSliceTimeoutCount_.load())
              + " active_slice_timeout_dropped_events="
              + std::to_string(activeSliceTimeoutDroppedEvents_.load())
              + " slice_buffer_allocations="
              + std::to_string(sliceBufferPool_->allocations.load())
              + " slice_buffer_reuses="
              + std::to_string(sliceBufferPool_->reuses.load())
              + " slice_buffer_releases="
              + std::to_string(sliceBufferPool_->releases.load())
              + " slice_buffer_discards="
              + std::to_string(sliceBufferPool_->discards.load())
              + " slice_buffer_cache_peak="
              + std::to_string(sliceBufferPool_->cachePeak.load())
              + " callback_priority_successes="
              + std::to_string(callbackPrioritySuccesses_.load())
              + " callback_priority_attempts="
              + std::to_string(callbackPriorityAttempts_.load())
              + " source_lag_growth_us=" + std::to_string(sourceLagGrowthUs_.load())
              + " cd_queue_peak_bytes=" + std::to_string(cdQueuePeakBytes_.load())
              + " slicer_peak_bytes=" + std::to_string(eventBufferPeakBytes_.load())
              + " slice_queue_peak_bytes=" + std::to_string(sliceQueuePeakBytes_.load()));
    Log::info("Prophesee", "Camera streaming stopped.");
}
