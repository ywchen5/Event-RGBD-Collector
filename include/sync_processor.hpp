#pragma once

#include <iostream>
#include <thread>
#include <mutex>
#include <atomic>
#include <deque>
#include <vector>
#include <cstdint>
#include <functional>

#include "orbbec_processor.hpp"
#include "prophesee_processor.hpp"

/**
 * @brief A synchronised pair: one Orbbec frame matched with one event slice.
 *
 *        Both sensors are driven by the same hardware trigger.  Runtime
 *        matching therefore checks the progress of both trigger timelines
 *        and only emits a pair when their mapped timestamps are within a
 *        bounded residual.  A missing item on either side is discarded
 *        without changing the long-term clock offset.
 */
struct SyncedPair {
    OrbbecFrameData  orbbec;
    EventSliceData   events;

    // Optional CD visualisation frame closest in time
    CdFrameData      cdFrame;

    // Sequence number (0-based) – monotonically increasing
    uint64_t         seqNum = 0;

    // Cross-clock diff (for monitoring only)
    //   = events.startTs − (orbbec.colorTimestampUs + deltaOrbToEvs)
    int64_t          clockDiffUs = 0;

    // Orbbec timestamps mapped into the event-camera timestamp domain using
    // the sync processor's current deltaOrbToEvs estimate.
    int64_t          mappedColorTimestampUs = 0;
    int64_t          mappedDepthTimestampUs = 0;
    int64_t          deltaOrbToEvsUs = 0;
    int              appliedRgbFrameOffset = 0;

    bool valid = false;
};

/**
 * @brief SyncProcessor – runs in a dedicated thread, continuously drains
 *        the OrbbecProcessor and PropheseeProcessor front-buffers and
 *        pairs them using continuity checks plus a timestamp residual gate.
 *
 *  Design rationale
 *  ────────────────
 *  Both cameras share the same hardware trigger (Orbbec in SECONDARY
 *  mode, Prophesee trigger-in on MAIN channel).  At 30 fps every
 *  ~33.3 ms a trigger fires, producing:
 *
 *      • Exactly 1 Orbbec frameset  (depth + color)
 *      • Exactly 1 event slice      (events between two trigger edges)
 *
 *  A small ring-buffer on each side absorbs arrival jitter.  Raw frame
 *  indices, producer/trigger sequence numbers and timestamp periods are
 *  tracked between accepted pairs.  Timestamp mapping decides which side
 *  is stale when one stream has skipped an item.
 *
 *  Strategy hierarchy (in order of priority):
 *  ──────────────────────────────────────────
 *  1. **Continuity check** – compare progress since the last valid pair.
 *  2. **Residual gate**    – never emit a pair farther than half a frame.
 *  3. **Stall guard**      – if one buffer grows > MAX_LEAD while the
 *                            other is empty, the leading sensor is too
 *                            far ahead; drop its oldest frame to stay
 *                            bounded.
 *  4. **Clock tracking**   – update drift only from stable valid pairs.
 */
class SyncProcessor {
public:
    /**
     * @param orbbec     Reference to a running OrbbecProcessor.
     * @param prophesee  Reference to a running PropheseeProcessor.
     */
    SyncProcessor(OrbbecProcessor &orbbec, PropheseeProcessor &prophesee);
    ~SyncProcessor();

    /// Start the sync thread.  Non-blocking.
    void start();

    /// Request stop and join.
    void stop();

    /// Thread-safe: copy the latest synchronised pair.
    /// @return true if a new pair was available since the last call.
    bool getLatestPair(SyncedPair &out);

    /// Thread-safe: pop the oldest queued synchronised pair. Used by recorder.
    /// @return true if a pair was available.
    bool popPair(SyncedPair &out);

    /// Number of queued pairs waiting for the recorder/main thread.
    size_t pairQueueSize() const;

    /// Check running state.
    bool isRunning() const { return running_.load(); }

    /// Register a user callback that fires on every new pair (called from
    /// the sync thread – keep it short or copy the data and return).
    using PairCallback = std::function<void(const SyncedPair &)>;
    void setCallback(PairCallback cb);

private:
    void syncLoop();
 
    /// Bootstrap: find the first truly matching pair by timestamp
    /// nearest-neighbour, discard startup junk, and initialise delta.
    /// Returns true once alignment is established.
    bool bootstrapAlignment();

    // ── References to the two producers ────────────────────────────────
    OrbbecProcessor    &orbbec_;
    PropheseeProcessor &prophesee_;

    // ── Bootstrap state ────────────────────────────────────────────────
    //    Before aligned_==true we are in startup phase: accumulate data
    //    from both sides, then find the first real match.  This handles
    //    the case where one device starts much earlier than the other.
    bool     aligned_               = false;
    static constexpr size_t MIN_BOOTSTRAP_SAMPLES = 1;
    static constexpr int64_t RGB_PHASE_THRESHOLD_US = 50000;
    int      appliedRgbFrameOffset_ = 0;
    int64_t  startupHostPhaseUs_ = 0;

    // ── Internal FIFO buffers ──────────────────────────────────────────
    //    Drain the per-sensor front-buffers into these deques so that
    //    we never miss a frame even if the main thread is slow.
    static constexpr size_t MAX_BUFFER = 120;   // ~4 s @ 30 fps
    static constexpr size_t MAX_LEAD   = 10;    // stall-guard threshold
    std::deque<OrbbecFrameData> orbBuf_;
    std::deque<EventSliceData>  evsBuf_;

    // ── Clock-offset estimate ──────────────────────────────────────────
    //    deltaOrbToEvs_ maps Orbbec timestamps onto the event timeline.
    //    Initialised during bootstrap, then maintained only from continuous,
    //    low-residual pairs.  Discrete frame-phase errors never enter the EMA.
    int64_t  deltaOrbToEvs_      = 0;     // µs
    int64_t  initialDelta_       = 0;
    static constexpr double DRIFT_ALPHA = 0.1;
    static constexpr int64_t DRIFT_SAMPLE_LIMIT_US = 2000;
    static constexpr int64_t MAX_DRIFT_UPDATE_US = 100;
    static constexpr uint32_t RECOVERY_STABLE_PAIRS = 5;
    uint32_t recoveryPairsRemaining_ = 0;

    // ── Runtime continuity and residual gate ───────────────────────────
    static constexpr int64_t FRAME_INTERVAL_US = 33333;  // 30 fps
    static constexpr int64_t MATCH_TOLERANCE_US = FRAME_INTERVAL_US / 2;

    bool     haveLastAcceptedPair_ = false;
    uint64_t lastRawColorFrameIndex_ = 0;
    uint64_t lastOrbProducedSeq_ = 0;
    uint64_t lastEventSliceSeq_ = 0;
    uint64_t lastEventTriggerStartSeq_ = 0;
    int64_t  lastOrbTimestampUs_ = 0;
    int64_t  lastEventStartTimestampUs_ = 0;

    // ── Sequence counter ───────────────────────────────────────────────
    uint64_t nextSeq_ = 0;

    // ── Front-buffer for the consumer ──────────────────────────────────
    SyncedPair        pairFront_;
    std::mutex        pairMutex_;
    std::atomic<bool> newPairReady_{false};

    static constexpr size_t MAX_PAIR_QUEUE = 300; // ~10 s @ 30 fps
    std::deque<SyncedPair>  pairQueue_;
    mutable std::mutex      pairQueueMutex_;
    std::atomic<uint64_t>   pairQueueDropCount_{0};

    // ── Optional user callback ─────────────────────────────────────────
    PairCallback      callback_;
    std::mutex        cbMutex_;

    // ── Threading ──────────────────────────────────────────────────────
    std::thread       workerThread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stopRequested_{false};

    // ── Diagnostics ────────────────────────────────────────────────────
    uint64_t pairCount_      = 0;
    uint64_t totalPairCount_ = 0;   // never reset
    uint64_t orbDropCount_   = 0;
    uint64_t evsDropCount_   = 0;
    uint64_t phaseOrbDropCount_ = 0;
    uint64_t phaseEvsDropCount_ = 0;
    uint64_t phaseRejectCount_ = 0;
    uint64_t incompleteEventSliceCount_ = 0;
    uint64_t incompleteEventLogCount_ = 0;
    uint64_t driftRejectCount_ = 0;
    uint64_t mismatchLogCount_ = 0;
    uint64_t orbEnqueueLogCount_ = 0;
    std::vector<int64_t> diffSamples_;  // for periodic average / max
    std::chrono::steady_clock::time_point startTime_;
};
