#include "prophesee_processor.hpp"
#include "logger.hpp"
#include <chrono>
#include <cstring>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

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
//  Construction / Destruction
// ============================================================================

PropheseeProcessor::PropheseeProcessor(int accumulationTimeUs,
                                       const std::string &filePath)
    : accumulationTimeUs_(accumulationTimeUs)
    , filePath_(filePath)
{
    // ── Open the camera ────────────────────────────────────────────────
    if (filePath_.empty()) {
        cam_ = Metavision::Camera::from_first_available();
    } else {
        cam_ = Metavision::Camera::from_file(filePath_);
    }

    // ── Sensor geometry ────────────────────────────────────────────────
    auto &geometry = cam_.geometry();
    width_  = geometry.width();
    height_ = geometry.height();
    Log::info("Prophesee", "Sensor geometry: " + std::to_string(width_) + " x " + std::to_string(height_));

    // ── Biases (diff_on = 76, diff_off = 20) ──────────────────────────
    try {
        auto *biases = cam_.biases().get_facility();
        if (biases) {
            biases->set("bias_diff_on",  76);
            biases->set("bias_diff_off", 20);
            Log::info("Prophesee", "Biases set: diff_on=76, diff_off=20");
        }
    }
    catch (const std::exception &e) {
        Log::warn("Prophesee", std::string("Could not set biases: ") + e.what());
    }

    // ── ERC (Event Rate Control) – 20 M events/sec ────────────────────
    try {
        auto &erc = cam_.erc_module();
        erc.enable(true);
        erc.set_cd_event_rate(20000000); // @code-review: control the max event rate
        Log::info("Prophesee", "ERC enabled at 20M events/sec");
    }
    catch (const std::exception &e) {
        Log::warn("Prophesee", std::string("Could not configure ERC: ") + e.what());
    }

    // ── External trigger (MAIN channel, rising edge) ───────────────────
    try {
        auto *trigger_in = cam_.get_device().get_facility<Metavision::I_TriggerIn>();
        if (trigger_in) {
            trigger_in->enable(Metavision::I_TriggerIn::Channel::Main);
            Log::info("Prophesee", "Trigger-in enabled on MAIN channel");
        }
    }
    catch (const std::exception &e) {
        Log::warn("Prophesee", std::string("Could not enable trigger-in: ") + e.what());
    }

    Log::info("Prophesee", "Initialised.");
}

PropheseeProcessor::~PropheseeProcessor() {
    stop();
    Log::info("Prophesee", "Destroyed.");
}

// ============================================================================
//  Thread management
// ============================================================================

void PropheseeProcessor::start() {
    if (running_.load()) return;

    stopRequested_.store(false);
    running_.store(true);
    workerThread_ = std::thread(&PropheseeProcessor::processingLoop, this);
    Log::info("Prophesee", "Worker thread started.");
}

void PropheseeProcessor::stop() {
    if (!running_.load()) return;

    stopRequested_.store(true);
    if (workerThread_.joinable()) {
        workerThread_.join();
    }
    running_.store(false);
    Log::info("Prophesee", "Worker thread stopped.");
}

// ============================================================================
//  Thread-safe accessors
// ============================================================================

bool PropheseeProcessor::getLatestSlice(EventSliceData &out) {
    std::lock_guard<std::mutex> lock(sliceMutex_);
    if (sliceQueue_.empty()) return false;

    out = sliceQueue_.back();   // peek at newest
    return true;
}

bool PropheseeProcessor::popSlice(EventSliceData &out) {
    std::lock_guard<std::mutex> lock(sliceMutex_);
    if (sliceQueue_.empty()) return false;

    out = std::move(sliceQueue_.front());
    sliceQueue_.pop_front();
    const uint64_t eventCount = static_cast<uint64_t>(out.events.size());
    sliceQueueEventCount_.fetch_sub(eventCount, std::memory_order_relaxed);
    sliceQueueBytes_.fetch_sub(eventCount * sizeof(CdEvent), std::memory_order_relaxed);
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

void PropheseeProcessor::publishEventBufferStats() {
    const uint64_t count = static_cast<uint64_t>(eventBuffer_.size());
    const uint64_t capacity = static_cast<uint64_t>(eventBuffer_.capacity());
    const uint64_t bytes = count * sizeof(CdEvent);

    eventBufferCount_.store(count, std::memory_order_relaxed);
    eventBufferCapacity_.store(capacity, std::memory_order_relaxed);
    eventBufferBytes_.store(bytes, std::memory_order_relaxed);
    eventBufferCapacityBytes_.store(capacity * sizeof(CdEvent), std::memory_order_relaxed);
    updateAtomicMax(eventBufferPeakBytes_, bytes);

    int64_t coverageUs = 0;
    if (eventBuffer_.size() >= 2) {
        coverageUs = std::max<int64_t>(0, eventBuffer_.back().t - eventBuffer_.front().t);
    }
    eventBufferCoverageUs_.store(coverageUs, std::memory_order_relaxed);
}

// ============================================================================
//  Processing loop (runs on worker thread)
// ============================================================================

void PropheseeProcessor::processingLoop() {
    // ── PeriodicFrameGenerationAlgorithm for visualisation ─────────────
    Metavision::PeriodicFrameGenerationAlgorithm frameGen(
        width_, height_, accumulationTimeUs_, /* fps */ 30);

    frameGen.set_output_callback(
        [this](Metavision::timestamp ts, cv::Mat &frame) {
            // Convert OpenCV Mat to raw byte buffer and publish
            CdFrameData fData;
            fData.width  = static_cast<uint32_t>(frame.cols);
            fData.height = static_cast<uint32_t>(frame.rows);
            fData.ts     = ts;

            size_t bytes = frame.total() * frame.elemSize();
            fData.frameData.resize(bytes);
            std::memcpy(fData.frameData.data(), frame.data, bytes);
            fData.valid = true;

            {
                std::lock_guard<std::mutex> lock(frameMutex_);
                frameFront_ = std::move(fData);
                newFrameReady_.store(true);
            }
        });

    // ── CD event callback ──────────────────────────────────────────────
    //    • Feed events to PeriodicFrameGenerationAlgorithm for visualisation
    //    • Buffer raw events for trigger-based slicing
    cam_.cd().add_callback(
        [this, &frameGen](const Metavision::EventCD *begin,
                          const Metavision::EventCD *end) {
            const int64_t callbackStartUs = steadyNowUs();
            const int64_t callbackHostReceiptUs = callbackStartUs;
            const uint64_t batchEventCount = static_cast<uint64_t>(end - begin);

            // 1) Feed to frame generator
            frameGen.process_events(begin, end);

            // 2) Buffer for trigger slicing (only after first trigger)
            if (triggerActive_) {
                for (auto it = begin; it != end; ++it) {
                    eventBuffer_.push_back({
                        static_cast<uint16_t>(it->x),
                        static_cast<uint16_t>(it->y),
                        static_cast<int16_t>(it->p),
                        static_cast<int64_t>(it->t)
                    });
                }
            }

            publishEventBufferStats();

            // Publish callback/source diagnostics only after all hot-path work
            // is complete, so callbackDuration measures the real callback cost.
            cdBatchCount_.fetch_add(1, std::memory_order_relaxed);
            cdEventCount_.fetch_add(batchEventCount, std::memory_order_relaxed);
            latestCdHostReceiptUs_.store(callbackHostReceiptUs, std::memory_order_relaxed);

            if (batchEventCount > 0) {
                const int64_t firstTs = static_cast<int64_t>(begin->t);
                const int64_t lastTs = static_cast<int64_t>((end - 1)->t);
                latestCdFirstTs_.store(firstTs, std::memory_order_relaxed);
                latestCdLastTs_.store(lastTs, std::memory_order_relaxed);

                if (!sourceLagBaselineReady_) {
                    sourceLagBaselineReady_ = true;
                    sourceLagBaseHostReceiptUs_ = callbackHostReceiptUs;
                    sourceLagBaseEventTs_ = lastTs;
                }
                const int64_t hostElapsedUs = callbackHostReceiptUs - sourceLagBaseHostReceiptUs_;
                const int64_t eventElapsedUs = lastTs - sourceLagBaseEventTs_;
                sourceLagGrowthUs_.store(hostElapsedUs - eventElapsedUs,
                                         std::memory_order_relaxed);
            }

            const int64_t callbackDurationUs = steadyNowUs() - callbackStartUs;
            latestCdCallbackDurationUs_.store(callbackDurationUs, std::memory_order_relaxed);
            cdCallbackDurationTotalUs_.fetch_add(
                static_cast<uint64_t>(std::max<int64_t>(0, callbackDurationUs)),
                std::memory_order_relaxed);
            updateAtomicMax(cdCallbackDurationWindowMaxUs_, callbackDurationUs);
            for (size_t i = 0; i < CALLBACK_DURATION_BOUNDS_US.size(); ++i) {
                if (callbackDurationUs <= CALLBACK_DURATION_BOUNDS_US[i]) {
                    cdCallbackDurationHistogram_[i].fetch_add(1, std::memory_order_relaxed);
                    break;
                }
            }
        });

    // ── External-trigger callback ──────────────────────────────────────
    //    Mirrors the Python trigger-slicing logic:
    //      - First rising edge → set active, record timestamp
    //      - Subsequent rising edges → flush buffer as a complete slice,
    //        reset buffer for the next interval
    cam_.ext_trigger().add_callback(
        [this](const Metavision::EventExtTrigger *begin,
               const Metavision::EventExtTrigger *end) {
            for (auto it = begin; it != end; ++it) {
                if (it->p != 1) continue;   // only rising edges

                int64_t currentTrigTs = static_cast<int64_t>(it->t);
                const int64_t currentTriggerHostReceiptUs = steadyNowUs();
                
                // @code-review: maybe a crucial part!!!
                // ── Minimum-interval filter ─────────────────────────
                //    Reject triggers that arrive less than MIN_TRIGGER_INTERVAL_US
                //    after the last accepted trigger.  This eliminates
                //    spurious double-triggers (bounce, dual-edge, etc.)
                // 过滤小于 20ms 的 trigger，避免重复触发
                if (triggerActive_ &&
                    (currentTrigTs - lastTriggerTs_) < MIN_TRIGGER_INTERVAL_US) {
                    trigRejected_++;
                    continue;  // skip this trigger
                }

                const uint64_t acceptedSeq = trigAccepted_.fetch_add(1) + 1;
                if (acceptedSeq <= 12) {
                    Log::info("Prophesee", "Trigger accepted #" + std::to_string(acceptedSeq)
                              + " ts=" + std::to_string(currentTrigTs) + " us"
                              + " active=" + std::to_string(triggerActive_ ? 1 : 0));
                }
                // @code-review: here the triggerActive_ design indicates that
                //    the trigger can only be activated once, so do not test the case where
                //    the trigger is deactivated and then reactivated for now.
                //    For future extension, this restarting mechanism can be used to improve the robustness of the system
                //    But for now, it is not essential for our system.
                if (!triggerActive_) {
                    // ── First trigger activation ───────────────────────
                    triggerActive_ = true;
                    lastTriggerTs_ = currentTrigTs;
                    lastTriggerHostReceiptUs_ = currentTriggerHostReceiptUs;

                    // Any events in the buffer that are AFTER the trigger
                    // belong to the first slice interval → keep them.
                    // Events before → discard.
                    auto keep = std::remove_if(
                        eventBuffer_.begin(), eventBuffer_.end(),
                        [currentTrigTs](const CdEvent &e) {
                            return e.t <= currentTrigTs;
                        });
                    eventBuffer_.erase(keep, eventBuffer_.end());
                    publishEventBufferStats();

                    Log::info("Prophesee", "First trigger at " + std::to_string(currentTrigTs) + " us");
                } else {
                    const int64_t triggerIntervalUs = currentTrigTs - lastTriggerTs_;
                    const uint64_t estimatedPeriods = static_cast<uint64_t>(std::max<int64_t>(
                        1, std::llround(static_cast<double>(triggerIntervalUs) /
                                        EXPECTED_TRIGGER_INTERVAL_US)));
                    latestTriggerIntervalUs_.store(triggerIntervalUs, std::memory_order_relaxed);
                    latestTriggerEstimatedPeriods_.store(estimatedPeriods, std::memory_order_relaxed);
                    if (estimatedPeriods > 1) {
                        triggerGapCount_.fetch_add(1, std::memory_order_relaxed);
                    }

                    // ── Subsequent trigger → slice the buffered events ──
                    // Partition: events with t <= currentTrigTs go into
                    // this slice; the rest stay for the next one.
                    std::vector<CdEvent> sliceEvents;
                    std::vector<CdEvent> remaining;
                    sliceEvents.reserve(eventBuffer_.size());

                    for (auto &ev : eventBuffer_) {
                        if (ev.t <= currentTrigTs) {
                            sliceEvents.push_back(ev);
                        } else {
                            remaining.push_back(ev);
                        }
                    }
                    eventBuffer_ = std::move(remaining);
                    publishEventBufferStats();

                    // Publish slice
                    if (!sliceEvents.empty()) {
                        const size_t sliceEventCount = sliceEvents.size();
                        EventSliceData slice;
                        slice.events  = std::move(sliceEvents);
                        slice.startTs = lastTriggerTs_;
                        slice.endTs   = currentTrigTs;
                        slice.triggerStartSeq = acceptedSeq - 1;
                        slice.triggerEndSeq = acceptedSeq;
                        slice.triggerStartHostReceiptUs = lastTriggerHostReceiptUs_;
                        slice.triggerEndHostReceiptUs = currentTriggerHostReceiptUs;
                        slice.valid   = true;
                        const int64_t sliceStartTs = slice.startTs;
                        const int64_t sliceEndTs = slice.endTs;
                        const uint64_t sliceSeq = slicesProduced_.fetch_add(1) + 1;
                        slice.sliceSeq = sliceSeq;

                        {
                            std::lock_guard<std::mutex> lock(sliceMutex_);
                            if (sliceQueue_.size() >= MAX_SLICE_QUEUE) {
                                const uint64_t droppedEvents = static_cast<uint64_t>(
                                    sliceQueue_.front().events.size());
                                sliceQueueEventCount_.fetch_sub(droppedEvents,
                                                                std::memory_order_relaxed);
                                sliceQueueBytes_.fetch_sub(droppedEvents * sizeof(CdEvent),
                                                           std::memory_order_relaxed);
                                sliceQueue_.pop_front();  // drop oldest
                                sliceQueueDropCount_.fetch_add(1, std::memory_order_relaxed);
                            }
                            const uint64_t queuedEvents = static_cast<uint64_t>(slice.events.size());
                            sliceQueue_.push_back(std::move(slice));
                            sliceQueueEventCount_.fetch_add(queuedEvents,
                                                            std::memory_order_relaxed);
                            const uint64_t newBytes = sliceQueueBytes_.fetch_add(
                                queuedEvents * sizeof(CdEvent), std::memory_order_relaxed)
                                + queuedEvents * sizeof(CdEvent);
                            updateAtomicMax(sliceQueuePeakBytes_, newBytes);
                        }
                        // if (sliceSeq <= 12) {
                        //     Log::info("Prophesee", "Slice produced #" + std::to_string(sliceSeq)
                        //               + " trigger_seq=" + std::to_string(acceptedSeq - 1)
                        //               + "->" + std::to_string(acceptedSeq)
                        //               + " start=" + std::to_string(sliceStartTs)
                        //               + " end=" + std::to_string(sliceEndTs)
                        //               + " dt=" + std::to_string(sliceEndTs - sliceStartTs)
                        //               + " us events=" + std::to_string(sliceEventCount));
                        // }
                    } else {
                        // if (acceptedSeq <= 12) {
                        //     Log::info("Prophesee", "Empty slice skipped trigger_seq="
                        //               + std::to_string(acceptedSeq - 1)
                        //               + "->" + std::to_string(acceptedSeq)
                        //               + " start=" + std::to_string(lastTriggerTs_)
                        //               + " end=" + std::to_string(currentTrigTs)
                        //               + " dt=" + std::to_string(currentTrigTs - lastTriggerTs_) + " us");
                        // }
                    }

                    lastTriggerTs_ = currentTrigTs;
                    lastTriggerHostReceiptUs_ = currentTriggerHostReceiptUs;
                }

                latestTriggerTs_.store(currentTrigTs, std::memory_order_relaxed);
                latestTriggerHostReceiptUs_.store(currentTriggerHostReceiptUs,
                                                   std::memory_order_relaxed);
            }
        });

    // ── Start the camera streaming ─────────────────────────────────────
    cam_.start();
    Log::info("Prophesee", "Camera streaming started.");

    // ── Callback-derived rate and backlog monitoring ───────────────────
    auto     fpsStart   = std::chrono::steady_clock::now();
    constexpr double FPS_LOG_INTERVAL_SEC = 5.0;
    uint64_t previousBatchCount = cdBatchCount_.load();
    uint64_t previousEventCount = cdEventCount_.load();
    uint64_t previousSliceCount = slicesProduced_.load();
    uint64_t previousAcceptedTriggers = trigAccepted_.load();
    uint64_t previousRejectedTriggers = trigRejected_.load();
    uint64_t previousTriggerGaps = triggerGapCount_.load();
    uint64_t previousSliceDrops = sliceQueueDropCount_.load();
    uint64_t previousCallbackDurationTotalUs = cdCallbackDurationTotalUs_.load();
    std::array<uint64_t, CALLBACK_DURATION_BOUNDS_US.size()> previousHistogram{};
    for (size_t i = 0; i < previousHistogram.size(); ++i) {
        previousHistogram[i] = cdCallbackDurationHistogram_[i].load();
    }

    // ── Spin while running ─────────────────────────────────────────────
    while (!stopRequested_.load() && cam_.is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));

        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - fpsStart).count();
        if (elapsed >= FPS_LOG_INTERVAL_SEC) {
            const uint64_t batchCount = cdBatchCount_.load();
            const uint64_t eventCount = cdEventCount_.load();
            const uint64_t sliceCount = slicesProduced_.load();
            const uint64_t acceptedTriggers = trigAccepted_.load();
            const uint64_t rejectedTriggers = trigRejected_.load();
            const uint64_t triggerGaps = triggerGapCount_.load();
            const uint64_t sliceDrops = sliceQueueDropCount_.load();
            const uint64_t callbackDurationTotalUs = cdCallbackDurationTotalUs_.load();

            const uint64_t windowBatches = batchCount - previousBatchCount;
            const uint64_t windowEvents = eventCount - previousEventCount;
            const uint64_t windowSlices = sliceCount - previousSliceCount;
            const uint64_t windowAcceptedTriggers = acceptedTriggers - previousAcceptedTriggers;
            const uint64_t windowRejectedTriggers = rejectedTriggers - previousRejectedTriggers;
            const uint64_t windowTriggerGaps = triggerGaps - previousTriggerGaps;
            const uint64_t windowSliceDrops = sliceDrops - previousSliceDrops;
            const uint64_t windowCallbackDurationUs =
                callbackDurationTotalUs - previousCallbackDurationTotalUs;

            evsFps_.store(windowSlices / elapsed);
            eventRate_.store(windowEvents / elapsed);

            std::array<uint64_t, CALLBACK_DURATION_BOUNDS_US.size()> histogramDelta{};
            for (size_t i = 0; i < histogramDelta.size(); ++i) {
                const uint64_t current = cdCallbackDurationHistogram_[i].load();
                histogramDelta[i] = current - previousHistogram[i];
                previousHistogram[i] = current;
            }
            const int64_t callbackMaxUs = cdCallbackDurationWindowMaxUs_.exchange(0);
            const double callbackAverageUs = windowBatches == 0 ? 0.0 :
                static_cast<double>(windowCallbackDurationUs) / windowBatches;
            const int64_t callbackP95Us = histogramPercentile(
                histogramDelta, CALLBACK_DURATION_BOUNDS_US, 0.95, callbackMaxUs);
            const int64_t callbackP99Us = histogramPercentile(
                histogramDelta, CALLBACK_DURATION_BOUNDS_US, 0.99, callbackMaxUs);

            const int64_t sourceLagUs = sourceLagGrowthUs_.load();
            const double sourceLagFrames = static_cast<double>(sourceLagUs) /
                                           EXPECTED_TRIGGER_INTERVAL_US;
            std::string lagLevel = "NORMAL";
            if (sourceLagUs > 5 * EXPECTED_TRIGGER_INTERVAL_US || windowSliceDrops > 0) {
                lagLevel = "OVERLOAD";
            } else if (sourceLagUs > 2 * EXPECTED_TRIGGER_INTERVAL_US) {
                lagLevel = "WARNING";
            } else if (sourceLagUs >= EXPECTED_TRIGGER_INTERVAL_US) {
                lagLevel = "TRANSITION";
            }

            Log::LogBlock blk("Event Source Monitor");
            blk.section("CD callback")
               .kv("Batches total/window", std::to_string(batchCount) + "/" +
                                            std::to_string(windowBatches))
               .kvf("Batch rate", windowBatches / elapsed, 1, " /s")
               .kv("Events total/window", std::to_string(eventCount) + "/" +
                                           std::to_string(windowEvents))
               .kvf("Events per batch", windowBatches == 0 ? 0.0 :
                                             static_cast<double>(windowEvents) / windowBatches,
                                             1)
               .kvf("Event rate", eventRate_.load() / 1e6, 3, " Mev/s")
               .kv("Latest ts range", std::to_string(latestCdFirstTs_.load()) + ".." +
                                      std::to_string(latestCdLastTs_.load()) + " us")
               .kv("Latest host receipt", latestCdHostReceiptUs_.load(), " us")
               .kvf("Callback avg", callbackAverageUs, 1, " us")
               .kv("Callback p95/p99", std::to_string(callbackP95Us) + "/" +
                                           std::to_string(callbackP99Us) + " us")
               .kv("Callback latest/max", std::to_string(latestCdCallbackDurationUs_.load()) +
                                             "/" + std::to_string(callbackMaxUs) + " us")
               .section("Source/trigger")
               .kv("Lag level", lagLevel)
               .kv("SDK/callback lag", std::to_string(sourceLagUs) + " us (" +
                                      std::to_string(sourceLagFrames) + " frames)")
               .kv("Triggers total/window", std::to_string(acceptedTriggers) + "/" +
                                               std::to_string(windowAcceptedTriggers))
               .kv("Rejected total/window", std::to_string(rejectedTriggers) + "/" +
                                              std::to_string(windowRejectedTriggers))
               .kv("Latest trigger ts", latestTriggerTs_.load(), " us")
               .kv("Trigger host receipt", latestTriggerHostReceiptUs_.load(), " us")
               .kv("Interval/periods", std::to_string(latestTriggerIntervalUs_.load()) +
                                         " us / " +
                                         std::to_string(latestTriggerEstimatedPeriods_.load()))
               .kv("Trigger gaps total/window", std::to_string(triggerGaps) + "/" +
                                                  std::to_string(windowTriggerGaps))
               .section("Buffers/drops")
               .kv("Event buffer events", eventBufferCount_.load())
               .kv("Event buffer capacity", eventBufferCapacity_.load())
               .kv("Event buffer coverage", eventBufferCoverageUs_.load(), " us")
               .kv("Event bytes/capacity", std::to_string(eventBufferBytes_.load()) + "/" +
                                             std::to_string(eventBufferCapacityBytes_.load()))
               .kv("Event peak bytes", eventBufferPeakBytes_.load())
               .kv("Slice queue slices", sliceQueueSize())
               .kv("Slice queue events", sliceQueueEventCount_.load())
               .kv("Slice bytes/peak", std::to_string(sliceQueueBytes_.load()) + "/" +
                                         std::to_string(sliceQueuePeakBytes_.load()))
               .kv("CD active drops", cdBatchDropCount_.load())
               .kv("Slice drops total/window", std::to_string(sliceDrops) + "/" +
                                                std::to_string(windowSliceDrops));
            Log::banner(blk.title(), blk.body(), 78);

            // Warning output is deliberately limited to this five-second
            // monitor cadence so overload evidence cannot create a log storm.
            if (lagLevel == "OVERLOAD") {
                Log::warn("Prophesee", "Event source overload evidence: lag="
                          + std::to_string(sourceLagUs) + " us, slice_queue_drops_window="
                          + std::to_string(windowSliceDrops)
                          + ". Phase A records evidence only; shedding is not enabled yet.");
            } else if (lagLevel == "WARNING") {
                Log::warn("Prophesee", "Event source lag warning: "
                          + std::to_string(sourceLagUs) + " us ("
                          + std::to_string(sourceLagFrames) + " frames).");
            }
            if (windowTriggerGaps > 0) {
                Log::warn("Prophesee", "Observed " + std::to_string(windowTriggerGaps)
                          + " trigger interval(s) spanning multiple expected periods.");
            }
            if (callbackMaxUs > EXPECTED_TRIGGER_INTERVAL_US) {
                Log::warn("Prophesee", "CD callback exceeded one frame period: max="
                          + std::to_string(callbackMaxUs) + " us.");
            }

            previousBatchCount = batchCount;
            previousEventCount = eventCount;
            previousSliceCount = sliceCount;
            previousAcceptedTriggers = acceptedTriggers;
            previousRejectedTriggers = rejectedTriggers;
            previousTriggerGaps = triggerGaps;
            previousSliceDrops = sliceDrops;
            previousCallbackDurationTotalUs = callbackDurationTotalUs;
            fpsStart   = now;
        }
    }

    // ── Cleanup ────────────────────────────────────────────────────────
    cam_.stop();
    Log::info("Prophesee", "Final event diagnostics: cd_batches="
              + std::to_string(cdBatchCount_.load())
              + " cd_events=" + std::to_string(cdEventCount_.load())
              + " active_cd_drops=" + std::to_string(cdBatchDropCount_.load())
              + " triggers_accepted=" + std::to_string(trigAccepted_.load())
              + " triggers_rejected=" + std::to_string(trigRejected_.load())
              + " trigger_gaps=" + std::to_string(triggerGapCount_.load())
              + " slices=" + std::to_string(slicesProduced_.load())
              + " slice_queue_drops=" + std::to_string(sliceQueueDropCount_.load())
              + " source_lag_growth_us=" + std::to_string(sourceLagGrowthUs_.load())
              + " event_buffer_peak_bytes=" + std::to_string(eventBufferPeakBytes_.load())
              + " slice_queue_peak_bytes=" + std::to_string(sliceQueuePeakBytes_.load()));
    Log::info("Prophesee", "Camera streaming stopped.");
}
