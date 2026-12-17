#pragma once

#include <iostream>
#include <thread>
#include <mutex>
#include <atomic>
#include <array>
#include <vector>
#include <deque>
#include <cstdint>
#include <limits>
#include <condition_variable>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <cstddef>

// Metavision SDK
#include <metavision/sdk/base/events/event_cd.h>
#include <metavision/sdk/driver/camera.h>
#include <metavision/sdk/core/algorithms/periodic_frame_generation_algorithm.h>
#include <metavision/hal/facilities/i_trigger_in.h>
#include <metavision/hal/facilities/i_ll_biases.h>
#include <metavision/hal/facilities/i_erc_module.h>

/**
 * @brief A single CD event (x, y, polarity, timestamp).
 *
 * Use the SDK type end-to-end so a complete producer chunk can be appended
 * with one bulk vector operation instead of reconstructing every event.
 * Its native 16-byte layout is converted to the existing packed HDF5 type by
 * DataRecorder, so the on-disk format remains unchanged.
 */
using CdEvent = Metavision::EventCD;
using CdEventBuffer = std::vector<CdEvent>;
static_assert(std::is_standard_layout<CdEvent>::value,
              "CdEvent must remain standard-layout for HDF5 field offsets");
static_assert(std::is_trivially_copyable<CdEvent>::value,
              "CdEvent must support an optimized bulk copy");
static_assert(sizeof(CdEvent) == 16,
              "Unexpected Metavision EventCD ABI; review HDF5 memory type");
static_assert(offsetof(CdEvent, x) == 0 && offsetof(CdEvent, y) == 2 &&
              offsetof(CdEvent, p) == 4 && offsetof(CdEvent, t) == 8,
              "Unexpected Metavision EventCD field layout");

struct PropheseeBiasConfig {
    std::optional<int32_t> diffOn;
    std::optional<int32_t> diffOff;
    std::optional<int32_t> fo;
    std::optional<int32_t> hpf;
    std::optional<int32_t> refr;
    std::optional<int32_t> diff;
};

struct PropheseeErcConfig {
    bool enable = true;
    uint32_t eventRate = 80000000;
};

enum class EventDropReason : uint8_t {
    None = 0,
    CdQueueOverflow,
    ChunkPoolExhausted,
    TriggerTimeout,
    UnknownInputGap
};

inline const char *eventDropReasonName(EventDropReason reason) {
    switch (reason) {
    case EventDropReason::None: return "none";
    case EventDropReason::CdQueueOverflow: return "cd_queue_overflow";
    case EventDropReason::ChunkPoolExhausted: return "chunk_pool_exhausted";
    case EventDropReason::TriggerTimeout: return "trigger_timeout";
    case EventDropReason::UnknownInputGap: return "unknown_input_gap";
    }
    return "unknown";
}

/**
 * @brief A trigger-sliced batch of events – all events that occurred
 *        between two consecutive rising-edge trigger signals.
 *        Mirrors the Python slice_queue.put({'event_volume', 'start_ts', 'end_ts'}).
 */
struct EventSliceData {
    std::shared_ptr<const CdEventBuffer> events;
    int64_t startTs = 0;   // µs – timestamp of the slice-start trigger
    int64_t endTs   = 0;   // µs – timestamp of the slice-end trigger
    uint64_t triggerStartSeq = 0;
    uint64_t triggerEndSeq = 0;
    uint64_t sliceSeq = 0;
    int64_t triggerStartHostReceiptUs = 0;
    int64_t triggerEndHostReceiptUs = 0;
    bool complete = true;
    uint64_t inputEventCount = 0;
    uint64_t savedEventCount = 0;
    uint64_t droppedEventCount = 0;
    EventDropReason dropReason = EventDropReason::None;
    bool valid      = false;

    size_t eventCount() const noexcept {
        return events ? events->size() : 0;
    }

    const CdEvent *eventData() const noexcept {
        return events && !events->empty() ? events->data() : nullptr;
    }
};

/**
 * @brief A periodic CD frame produced by PeriodicFrameGenerationAlgorithm
 *        for visualisation purposes.
 */
struct CdFrameData {
    std::vector<uint8_t> frameData;   // BGR or mono pixel buffer
    uint32_t width  = 0;
    uint32_t height = 0;
    int64_t  ts     = 0;              // µs – frame timestamp
    bool valid      = false;
};

/**
 * @brief PropheseeProcessor – runs in a dedicated thread, continuously
 *        processes events from a Prophesee event camera and provides:
 *
 *        1. Trigger-sliced event batches (EventSliceData) – for downstream
 *           algorithms that need precise trigger-synchronised data.
 *        2. Periodic CD frames (CdFrameData) – for real-time visualisation.
 *
 *        Configuration mirrors the Python PropheseeCamera class:
 *          - Runtime-configurable sensor biases
 *          - ERC enabled at 20 M events/sec
 *          - External trigger on MAIN channel
 *          - PeriodicFrameGenerationAlgorithm (accumulation 33 000 µs, 30 fps)
 *          - Trigger-based event slicing between consecutive rising edges
 */
class PropheseeProcessor {
public:
    /**
     * @param accumulationTimeUs  Accumulation time for frame generation (default 33 000 µs ≈ 30 fps).
     * @param filePath            Optional RAW file path.  If empty, the first available live camera is used.
     */
    explicit PropheseeProcessor(int accumulationTimeUs = 33000,
                                const std::string &filePath = "",
                                bool previewEnabled = true,
                                PropheseeBiasConfig biasConfig = {},
                                PropheseeErcConfig ercConfig = {});
    ~PropheseeProcessor();

    /// Start the processing thread.  Non-blocking.
    void start();

    /// Request the processing thread to stop and wait for it to join.
    void stop();

    // @code-review: the same logic for both frame and event slices.
    /// Thread-safe: copy the latest trigger-sliced event batch (peek).
    /// @return true if a new slice was available since the last call.
    bool getLatestSlice(EventSliceData &out);

    /// Thread-safe: pop the oldest queued slice (FIFO).  Used by SyncProcessor.
    /// @return true if a slice was available.
    bool popSlice(EventSliceData &out);

    /// Number of slices currently queued.
    size_t sliceQueueSize() const;

    /// Thread-safe: copy the latest CD visualisation frame.
    /// @return true if a new frame was available since the last call.
    bool getLatestFrame(CdFrameData &out);

    /// Check whether the processing thread is running.
    bool isRunning() const { return running_.load(); }

    /// Sensor geometry
    int sensorWidth()  const { return width_;  }
    int sensorHeight() const { return height_; }

private:
    /// Main loop running on the worker thread.
    void processingLoop();
    void slicerLoop();
    void previewLoop();
    void publishEventBufferStats();
    void initialiseChunkPool();
    void initialiseSliceBufferPool();
    std::shared_ptr<CdEventBuffer> acquireSliceBuffer();

    // ── Camera / SDK objects ───────────────────────────────────────────
    Metavision::Camera cam_;
    int width_  = 0;
    int height_ = 0;
    int accumulationTimeUs_;
    std::string filePath_;
    bool previewEnabled_ = true;
    PropheseeBiasConfig biasConfig_;
    PropheseeErcConfig ercConfig_;
    std::unique_ptr<Metavision::PeriodicFrameGenerationAlgorithm> frameGenerator_;

    // ── Stats (readable from SyncProcessor monitor) ─────────────────────
    std::atomic<double> evsFps_{0.0};
    std::atomic<double> eventRate_{0.0};  // events per second
public:
    double fps() const { return evsFps_.load(); }
    double eventRate() const { return eventRate_.load(); }
private:

    // ── Threading ──────────────────────────────────────────────────────
    std::thread       workerThread_;
    std::thread       slicerThread_;
    std::thread       previewThread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stopRequested_{false};
    std::atomic<bool> pipelineStopRequested_{false};

    // ── Trigger-sliced events (bounded queue) ──────────────────────────
    static constexpr size_t MAX_SLICE_QUEUE = 10;
    std::deque<EventSliceData> sliceQueue_;
    mutable std::mutex         sliceMutex_;

    // Queue-residency diagnostics. These are updated while sliceMutex_ is
    // held, then published atomically so the monitor never has to traverse
    // event payloads on the hot path.
    std::atomic<uint64_t> sliceQueueEventCount_{0};
    std::atomic<uint64_t> sliceQueueBytes_{0};
    std::atomic<uint64_t> sliceQueuePeakBytes_{0};
    std::atomic<uint64_t> sliceQueueDropCount_{0};

    // ── CD visualisation frame (front-buffer pattern) ──────────────────
    CdFrameData       frameFront_;
    std::mutex        frameMutex_;
    std::atomic<bool> newFrameReady_{false};

    // ── Bounded producer -> slicer pipeline ────────────────────────────
    struct CdChunk {
        std::vector<Metavision::EventCD> events;
    };

    struct TriggerMarker {
        int64_t timestampUs = 0;
        int64_t hostReceiptUs = 0;
        uint64_t sequence = 0;
    };

    struct CdGap {
        int64_t firstTs = 0;
        int64_t lastTs = 0;
        uint64_t eventCount = 0;
        EventDropReason reason = EventDropReason::None;
    };

    struct SlicerInput {
        enum class Type : uint8_t { CdChunk, Trigger, Gap };
        Type type = Type::CdChunk;
        std::shared_ptr<CdChunk> chunk;
        TriggerMarker trigger;
        CdGap gap;
    };

    static constexpr size_t CD_CHUNK_EVENT_CAPACITY = 65536;
    static constexpr size_t MAX_QUEUED_CD_CHUNKS = 32;
    static constexpr uint64_t MAX_CD_QUEUE_BYTES = 32ULL * 1024ULL * 1024ULL;
    static constexpr size_t CD_CHUNK_POOL_SIZE = 40;
    static constexpr size_t MAX_PREVIEW_CHUNKS = 2;
    static constexpr size_t INITIAL_SLICE_EVENT_CAPACITY =
        CD_CHUNK_EVENT_CAPACITY * 12;
    static constexpr size_t MAX_CACHED_SLICE_BUFFERS = 8;
    // A missing trigger must not turn the current, not-yet-closed slice into
    // an unbounded event accumulator. Five nominal frame periods tolerate
    // normal scheduling jitter while still bounding recovery latency. The
    // byte limit is an independent guard for unusually high event rates.
    static constexpr int64_t MAX_ACTIVE_SLICE_COVERAGE_US = 5 * 33333;
    static constexpr uint64_t MAX_ACTIVE_SLICE_BYTES = 64ULL * 1024ULL * 1024ULL;

    struct SliceBufferPoolState {
        std::mutex mutex;
        std::vector<std::unique_ptr<CdEventBuffer>> cached;
        std::atomic<uint64_t> allocations{0};
        std::atomic<uint64_t> reuses{0};
        std::atomic<uint64_t> releases{0};
        std::atomic<uint64_t> discards{0};
        std::atomic<uint64_t> cacheCount{0};
        std::atomic<uint64_t> cachePeak{0};
    };

    std::vector<std::shared_ptr<CdChunk>> cdChunkPool_;
    size_t nextPoolSearchIndex_ = 0;
    std::shared_ptr<CdChunk> fillingChunk_;
    std::deque<SlicerInput> slicerInputQueue_;
    std::deque<std::shared_ptr<CdChunk>> previewQueue_;
    mutable std::mutex inputMutex_;
    std::condition_variable slicerCv_;
    std::condition_variable previewCv_;
    size_t queuedCdChunkCount_ = 0;
    uint64_t queuedCdEventCount_ = 0;
    std::shared_ptr<SliceBufferPoolState> sliceBufferPool_;

    std::shared_ptr<CdChunk> acquireChunkLocked();
    void sealFillingChunkLocked();
    bool dropOldestCdChunkLocked(EventDropReason reason);
    void appendGapAtTailLocked(int64_t firstTs, int64_t lastTs,
                               uint64_t eventCount, EventDropReason reason);
    void coalesceAdjacentGapsLocked();
    void publishCdQueueStatsLocked();

    // Slicer-owned state. Only atomic snapshots are read by the monitor.
    std::shared_ptr<CdEventBuffer> eventBuffer_;
    int64_t              lastTriggerTs_ = 0;
    int64_t              lastTriggerHostReceiptUs_ = 0;
    bool                 triggerActive_ = false;

    // Trigger callback filter state, protected by inputMutex_.
    int64_t producerLastTriggerTs_ = 0;
    bool producerTriggerActive_ = false;

    // CD callback diagnostics. The SDK callback owns the non-atomic baseline
    // values; only the published values are read by the monitor thread.
    static constexpr int64_t EXPECTED_TRIGGER_INTERVAL_US = 33333;
    static constexpr std::array<int64_t, 12> CALLBACK_DURATION_BOUNDS_US = {
        50, 100, 250, 500, 1000, 2000,
        5000, 10000, 20000, 50000, 100000,
        std::numeric_limits<int64_t>::max()
    };
    std::atomic<uint64_t> cdBatchCount_{0};
    std::atomic<uint64_t> cdEventCount_{0};
    std::atomic<uint64_t> cdBatchDropCount_{0};
    std::atomic<uint64_t> cdDroppedEventCount_{0};
    std::atomic<uint64_t> cdQueueShedCount_{0};
    std::atomic<int64_t>  latestCdFirstTs_{0};
    std::atomic<int64_t>  latestCdLastTs_{0};
    std::atomic<int64_t>  latestCdHostReceiptUs_{0};
    std::atomic<int64_t>  latestCdCallbackDurationUs_{0};
    std::atomic<uint64_t> cdCallbackDurationTotalUs_{0};
    std::atomic<int64_t>  cdCallbackDurationWindowMaxUs_{0};
    std::array<std::atomic<uint64_t>, CALLBACK_DURATION_BOUNDS_US.size()>
        cdCallbackDurationHistogram_{};

    bool    sourceLagBaselineReady_ = false;
    int64_t sourceLagBaseHostReceiptUs_ = 0;
    int64_t sourceLagBaseEventTs_ = 0;
    std::atomic<int64_t> sourceLagGrowthUs_{0};

    std::atomic<uint64_t> eventBufferCount_{0};
    std::atomic<uint64_t> eventBufferCapacity_{0};
    std::atomic<uint64_t> eventBufferBytes_{0};
    std::atomic<uint64_t> eventBufferCapacityBytes_{0};
    std::atomic<uint64_t> eventBufferPeakBytes_{0};
    std::atomic<int64_t>  eventBufferCoverageUs_{0};
    std::atomic<uint64_t> slicerCopiedChunkCount_{0};
    std::atomic<uint64_t> slicerCopiedEventCount_{0};
    std::atomic<uint64_t> slicerCopyDurationTotalUs_{0};
    std::atomic<int64_t>  slicerCopyDurationWindowMaxUs_{0};
    std::atomic<uint64_t> slicerBufferGrowthCount_{0};
    std::atomic<bool>     activeSliceDiscarding_{false};
    std::atomic<uint64_t> activeSliceTimeoutCount_{0};
    std::atomic<uint64_t> activeSliceTimeoutDroppedEvents_{0};

    std::atomic<uint64_t> cdQueueChunkCount_{0};
    std::atomic<uint64_t> cdQueueEventCount_{0};
    std::atomic<uint64_t> cdQueueBytes_{0};
    std::atomic<uint64_t> cdQueuePeakBytes_{0};
    std::atomic<uint64_t> previewDropCount_{0};
    std::atomic<uint64_t> callbackPriorityAttempts_{0};
    std::atomic<uint64_t> callbackPrioritySuccesses_{0};

    // ── Trigger diagnostics ────────────────────────────────────────────
    //    Min interval filter: reject any rising edge closer than half
    //    a frame period to the previous accepted trigger.  This filters
    //    out double-triggers from bounce, dual-edge, or other causes.
    static constexpr int64_t MIN_TRIGGER_INTERVAL_US = 20000;  // 20 ms (~50 Hz max)
    std::atomic<uint64_t> trigAccepted_{0};
    std::atomic<uint64_t> trigRejected_{0};
    std::atomic<uint64_t> slicesProduced_{0};
    std::atomic<int64_t>  latestTriggerTs_{0};
    std::atomic<int64_t>  latestTriggerHostReceiptUs_{0};
    std::atomic<int64_t>  latestTriggerIntervalUs_{0};
    std::atomic<uint64_t> latestTriggerEstimatedPeriods_{0};
    std::atomic<uint64_t> triggerGapCount_{0};
    std::atomic<int64_t>  latestTriggerCallbackDurationUs_{0};
    std::atomic<int64_t>  triggerCallbackWindowMaxUs_{0};
    std::atomic<uint64_t> incompleteSlicesProduced_{0};
public:
    uint64_t trigAccepted() const { return trigAccepted_.load(); }
    uint64_t trigRejected() const { return trigRejected_.load(); }
    uint64_t slicesProduced() const { return slicesProduced_.load(); }
private:
};
