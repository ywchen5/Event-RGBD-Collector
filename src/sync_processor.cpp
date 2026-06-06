#include "sync_processor.hpp"
#include "logger.hpp"
#include <chrono>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <limits>
#include <sstream>

namespace {
constexpr double PI = 3.14159265358979323846;
}

// ============================================================================
//  Construction / Destruction
// ============================================================================

SyncProcessor::SyncProcessor(OrbbecProcessor &orbbec,
                             PropheseeProcessor &prophesee,
                             int64_t rgbEventVisualOffsetUs)
    : orbbec_(orbbec)
    , prophesee_(prophesee)
    , rgbEventVisualOffsetUs_(rgbEventVisualOffsetUs)
    , startTime_(std::chrono::steady_clock::now())
{
    Log::info("Sync", "Initialised. RGB-event visual offset: "
              + std::to_string(rgbEventVisualOffsetUs_) + " us.");
}

SyncProcessor::~SyncProcessor() {
    stop();
    Log::info("Sync", "Destroyed.");
}

// ============================================================================
//  Thread management
// ============================================================================

void SyncProcessor::start() {
    if (running_.load()) return;

    stopRequested_.store(false);
    running_.store(true);
    workerThread_ = std::thread(&SyncProcessor::syncLoop, this);
    Log::info("Sync", "Sync thread started.");
}

void SyncProcessor::stop() {
    if (!running_.load()) return;

    stopRequested_.store(true);
    if (workerThread_.joinable()) {
        workerThread_.join();
    }
    running_.store(false);
    Log::info("Sync", "Sync thread stopped.  Pairs=" + std::to_string(totalPairCount_)
             + "  OrbDrops=" + std::to_string(orbDropCount_)
             + "  EvsDrops=" + std::to_string(evsDropCount_));
}

// ============================================================================
//  Thread-safe accessor
// ============================================================================

bool SyncProcessor::getLatestPair(SyncedPair &out) {
    if (!newPairReady_.load()) return false;

    std::lock_guard<std::mutex> lock(pairMutex_);
    out = pairFront_;
    newPairReady_.store(false);
    return true;
}

bool SyncProcessor::popPair(SyncedPair &out) {
    std::lock_guard<std::mutex> lock(pairQueueMutex_);
    if (pairQueue_.empty()) return false;

    out = std::move(pairQueue_.front());
    pairQueue_.pop_front();
    return true;
}

size_t SyncProcessor::pairQueueSize() const {
    std::lock_guard<std::mutex> lock(pairQueueMutex_);
    return pairQueue_.size();
}

void SyncProcessor::setCallback(PairCallback cb) {
    std::lock_guard<std::mutex> lock(cbMutex_);
    callback_ = std::move(cb);
}

void SyncProcessor::purgeStartupQueues() {
    size_t orbDiscarded = orbBuf_.size();
    size_t evsDiscarded = evsBuf_.size();
    orbBuf_.clear();
    evsBuf_.clear();

    OrbbecFrameData orbTmp;
    while (orbbec_.popFrame(orbTmp)) {
        orbDiscarded++;
    }

    EventSliceData evsTmp;
    while (prophesee_.popSlice(evsTmp)) {
        evsDiscarded++;
    }

    std::this_thread::sleep_for(
        std::chrono::milliseconds(STARTUP_PURGE_SLEEP_MS));

    while (orbbec_.popFrame(orbTmp)) {
        orbDiscarded++;
    }
    while (prophesee_.popSlice(evsTmp)) {
        evsDiscarded++;
    }

    orbDropCount_ += orbDiscarded;
    evsDropCount_ += evsDiscarded;

    Log::info("Sync", "Startup purge complete after "
              + std::to_string(STARTUP_PURGE_SLEEP_MS)
              + " ms. Orb discarded=" + std::to_string(orbDiscarded)
              + " Evs discarded=" + std::to_string(evsDiscarded)
              + ". Waiting for fresh trigger data.");
}

// @code-review: here the bootstrap alignment procedure also indicates that we 
// can not do re-activation on trigger for now. The system has to be restarted
// if the trigger is deactivated and reactivated.
// for future extension, the restarting mechanism can be implemented 
// by extend the function of bootstrap procedure

// ============================================================================
//  Bootstrap alignment
// ============================================================================
//
//  At startup the two devices power up at different times.  One may have
//  accumulated many frames before the other delivers its first.  We
//  cannot compare raw timestamps across device clocks (they are in
//  completely different domains — e.g. Orbbec ~45 billion us vs
//  Prophesee ~16 million us).
//
//  Strategy after the startup purge:
//    1. Advance only the side whose sequence number is older.
//    2. Stop at the first equal sequence pair without consuming it.
//    3. Initialise deltaOrbToEvs_ for timestamp diagnostics only.
//
bool SyncProcessor::bootstrapAlignment() {
    size_t orbDiscarded = 0;
    size_t evsDiscarded = 0;

    while (!orbBuf_.empty() && !evsBuf_.empty()) {
        const int64_t colorIdx =
            static_cast<int64_t>(orbBuf_.front().colorFrameIndex);
        const int64_t targetTriggerStartSeq =
            colorIdx - COLOR_IDX_TO_TRIGGER_START_OFFSET;
        const int64_t triggerStartSeq =
            static_cast<int64_t>(evsBuf_.front().triggerStartSeq);

        if (triggerStartSeq < targetTriggerStartSeq) {
            evsBuf_.pop_front();
            evsDiscarded++;
            evsDropCount_++;
            continue;
        }

        if (triggerStartSeq > targetTriggerStartSeq) {
            orbBuf_.pop_front();
            orbDiscarded++;
            orbDropCount_++;
            continue;
        }

        break;
    }

    if (orbBuf_.empty() || evsBuf_.empty()) {
        return false;
    }

    int64_t orbTs = static_cast<int64_t>(orbBuf_.front().colorTimestampUs);
    int64_t evsTs = evsBuf_.front().startTs;
    const int64_t selectedColorIdx = static_cast<int64_t>(orbBuf_.front().colorFrameIndex);
    const int64_t selectedTriggerStartSeq =
        static_cast<int64_t>(evsBuf_.front().triggerStartSeq);
    const int64_t selectedTriggerEndSeq =
        static_cast<int64_t>(evsBuf_.front().triggerEndSeq);
    deltaOrbToEvs_ = evsTs - orbTs;
    initialDelta_  = deltaOrbToEvs_;
    const int64_t firstOrbHostUs = orbbec_.firstFrameHostArrivalUs();
    const int64_t firstTriggerHostUs = prophesee_.firstTriggerHostReceiptUs();
    const int64_t firstObservationDiffUs =
        (firstOrbHostUs != 0 && firstTriggerHostUs != 0) ? firstOrbHostUs - firstTriggerHostUs : 0;
    const int64_t estimatedFirstObservationOffsetFrames =
        static_cast<int64_t>(std::llround(static_cast<double>(firstObservationDiffUs) / FRAME_INTERVAL_US));
    const int64_t selectedOrbHostUs = orbBuf_.front().hostArrivalTimestampUs;
    const int64_t selectedTriggerStartHostUs = evsBuf_.front().triggerStartHostReceiptUs;
    const int64_t selectedTriggerEndHostUs = evsBuf_.front().triggerEndHostReceiptUs;

    {
        Log::LogBlock blk("Bootstrap Alignment");
        blk.kv("Orb discarded", orbDiscarded);
        blk.kv("Evs discarded", evsDiscarded);
        blk.kv("OrbTs", std::to_string(orbTs) + " us");
        blk.kv("EvsTs", std::to_string(evsTs) + " us");
        blk.kv("Delta (evs-orb)", std::to_string(deltaOrbToEvs_) + " us");
        blk.kv("Selected color_idx", selectedColorIdx);
        blk.kv("Selected trigger seq", std::to_string(selectedTriggerStartSeq)
               + "->" + std::to_string(selectedTriggerEndSeq));
        blk.kv("Required color_idx - trigger_start_seq",
               COLOR_IDX_TO_TRIGGER_START_OFFSET);
        blk.kv("First Orb host", std::to_string(firstOrbHostUs) + " us");
        blk.kv("First Trigger host", std::to_string(firstTriggerHostUs) + " us");
        blk.kv("First Orb - Trigger", std::to_string(firstObservationDiffUs) + " us");
        blk.kv("Estimated frame offset", estimatedFirstObservationOffsetFrames);
        blk.kv("First Orb indices", "color=" + std::to_string(orbbec_.firstFrameColorIndex())
               + " depth=" + std::to_string(orbbec_.firstFrameDepthIndex()));
        blk.kv("Selected Orb host", std::to_string(selectedOrbHostUs) + " us");
        blk.kv("Selected trigger host", std::to_string(selectedTriggerStartHostUs)
               + "->" + std::to_string(selectedTriggerEndHostUs) + " us");
        blk.kv("Selected Orb - trig start", std::to_string(selectedOrbHostUs - selectedTriggerStartHostUs) + " us");
        blk.kv("Selected Orb - trig end", std::to_string(selectedOrbHostUs - selectedTriggerEndHostUs) + " us");
        Log::banner(blk.title(), blk.body());
    }

    aligned_ = true;
    return true;
}

// ============================================================================
//  Sync loop
// ============================================================================

void SyncProcessor::syncLoop() {
    Log::info("Sync", "Waiting for both sensors...");

    auto lastMonitor = std::chrono::steady_clock::now();
    constexpr double MONITOR_INTERVAL_SEC = 5.0;

    while (!stopRequested_.load()) {
        bool hasData = false;

        // ── 1. Drain Orbbec queue into local deque ──────────────────
        {
            OrbbecFrameData tmp;
            while (orbbec_.popFrame(tmp)) {
                if (tmp.valid) {
                    if (orbBuf_.size() >= MAX_BUFFER) {
                        orbBuf_.pop_front();
                        orbDropCount_++;
                    }
                    orbBuf_.push_back(std::move(tmp));
                    hasData = true;
                }
            }
        }

        // ── 2. Drain Prophesee queue into local deque ───────────────
        {
            EventSliceData tmp;
            while (prophesee_.popSlice(tmp)) {
                if (tmp.valid) {
                    if (evsBuf_.size() >= MAX_BUFFER) {
                        evsBuf_.pop_front();
                        evsDropCount_++;
                    }
                    evsBuf_.push_back(std::move(tmp));
                    hasData = true;
                }
            }
        }

        // Discard startup and in-flight samples once either stream proves
        // that trigger-driven data is flowing.
        if (!startupPurgeComplete_ &&
            (orbBuf_.size() >= STARTUP_PURGE_THRESHOLD ||
             evsBuf_.size() >= STARTUP_PURGE_THRESHOLD)) {
            Log::info("Sync", "Startup purge threshold reached. OrbBuf:"
                      + std::to_string(orbBuf_.size())
                      + " EvsBuf:" + std::to_string(evsBuf_.size()));
            purgeStartupQueues();
            startupPurgeComplete_ = true;
            continue;
        }

        // ── 2.5  Bootstrap: wait for fresh data, then align ─────────
        if (!aligned_) {
            if (!startupPurgeComplete_ || !bootstrapAlignment()) {
                // Not ready yet – log status occasionally
                auto now = std::chrono::steady_clock::now();
                double elapsed = std::chrono::duration<double>(now - lastMonitor).count();
                if (elapsed >= MONITOR_INTERVAL_SEC) {
                    const std::string phase = startupPurgeComplete_
                        ? "Waiting for fresh bootstrap"
                        : "Waiting for startup purge threshold";
                    Log::info("Sync", phase + "... OrbBuf:" + std::to_string(orbBuf_.size())
                             + " EvsBuf:" + std::to_string(evsBuf_.size()));
                    lastMonitor = now;
                }

                if (!hasData) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                continue;   // skip pairing until aligned
            }
            // Bootstrap just succeeded – fall through to pairing
        }

        // ── 3. Color-index / trigger-sequence pairing ───────────────
        //
        //    Match the Orbbec color frame index to the event slice's
        //    trigger-start sequence using the fixed zero offset.
        //    Timestamps are diagnostics only.
        //
        while (!orbBuf_.empty() && !evsBuf_.empty()) {
            const int64_t colorIdx =
                static_cast<int64_t>(orbBuf_.front().colorFrameIndex);
            const int64_t targetTriggerStartSeq =
                colorIdx - COLOR_IDX_TO_TRIGGER_START_OFFSET;
            const int64_t triggerStartSeq =
                static_cast<int64_t>(evsBuf_.front().triggerStartSeq);

            if (triggerStartSeq < targetTriggerStartSeq) {
                evsBuf_.pop_front();
                evsDropCount_++;
                continue;
            }

            if (triggerStartSeq > targetTriggerStartSeq) {
                orbBuf_.pop_front();
                orbDropCount_++;
                continue;
            }

            // Pop matched pair
            auto evsData = std::move(evsBuf_.front());  evsBuf_.pop_front();
            auto orbData = std::move(orbBuf_.front());  orbBuf_.pop_front();

            int64_t orbTs = static_cast<int64_t>(orbData.colorTimestampUs);
            int64_t evsTs = evsData.startTs;
            int64_t pairDeltaOrbToEvs = deltaOrbToEvs_;
            int64_t mappedOrbTs = orbTs + pairDeltaOrbToEvs;
            int64_t visualMappedOrbTs = mappedOrbTs - rgbEventVisualOffsetUs_;
            int64_t clockDiff = evsTs - mappedOrbTs;
            int64_t visualClockDiff = evsTs - visualMappedOrbTs;

            // EMA drift tracking
            deltaOrbToEvs_ += static_cast<int64_t>(visualClockDiff * DRIFT_ALPHA);
            diffSamples_.push_back(std::abs(visualClockDiff));

            // Build synchronised pair
            SyncedPair pair;
            pair.orbbec      = std::move(orbData);
            pair.events      = std::move(evsData);
            pair.seqNum      = nextSeq_++;
            pair.clockDiffUs = clockDiff;
            pair.deltaOrbToEvsUs = pairDeltaOrbToEvs;
            pair.mappedColorTimestampUs = static_cast<int64_t>(pair.orbbec.colorTimestampUs) + pairDeltaOrbToEvs;
            pair.mappedDepthTimestampUs = static_cast<int64_t>(pair.orbbec.depthTimestampUs) + pairDeltaOrbToEvs;
            pair.rgbEventVisualOffsetUs = rgbEventVisualOffsetUs_;
            pair.visualMappedColorTimestampUs = pair.mappedColorTimestampUs - rgbEventVisualOffsetUs_;
            pair.visualClockDiffUs = visualClockDiff;
            pair.valid       = true;

            pairCount_++;
            totalPairCount_++;

            CdFrameData cdTmp;
            if (prophesee_.getLatestFrame(cdTmp) && cdTmp.valid) {
                pair.cdFrame = std::move(cdTmp);
            }

            {
                std::lock_guard<std::mutex> lock(pairMutex_);
                pairFront_ = pair;
                newPairReady_.store(true);
            }

            {
                std::lock_guard<std::mutex> lock(pairQueueMutex_);
                if (pairQueue_.size() >= MAX_PAIR_QUEUE) {
                    pairQueue_.pop_front();
                    pairQueueDropCount_.fetch_add(1);
                }
                pairQueue_.push_back(pair);
            }

            {
                std::lock_guard<std::mutex> lock(cbMutex_);
                if (callback_) {
                    callback_(pair);
                }
            }
        }

        // ── 4. Stall guard ─────────────────────────────────────────────
        if (orbBuf_.size() > MAX_LEAD && evsBuf_.empty()) {
            orbBuf_.pop_front();
            orbDropCount_++;
        }
        if (evsBuf_.size() > MAX_LEAD && orbBuf_.empty()) {
            evsBuf_.pop_front();
            evsDropCount_++;
        }

        // ── 5. Periodic monitoring ─────────────────────────────────────
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - lastMonitor).count();
        if (elapsed >= MONITOR_INTERVAL_SEC) {
            int64_t drift = deltaOrbToEvs_ - initialDelta_;
            double avgDiff = 0.0, maxDiff = 0.0;
            if (!diffSamples_.empty()) {
                avgDiff = static_cast<double>(
                    std::accumulate(diffSamples_.begin(), diffSamples_.end(), int64_t(0)))
                    / diffSamples_.size();
                maxDiff = static_cast<double>(
                    *std::max_element(diffSamples_.begin(), diffSamples_.end()));
                diffSamples_.clear();
            }

            double pairRate = pairCount_ / elapsed;

            // ── Compute FOVs (degrees) ──────────────────────────────────
            // FOV = 2 * atan(sensor_half_size / focal_length) * 180/pi
            // Event camera intrinsics (hardcoded from calibration)
            constexpr double EVT_FX = 1697.0566;
            constexpr int    EVT_W  = 1280;
            double evtFovH = 2.0 * std::atan(EVT_W / (2.0 * EVT_FX)) * 180.0 / PI;

            // Orbbec RGB intrinsics (from camera API)
            auto orbIntr = orbbec_.colorIntrinsics();
            double orbFovH = 0;
            if (orbIntr.fx > 0 && orbIntr.width > 0) {
                orbFovH = 2.0 * std::atan(orbIntr.width / (2.0 * orbIntr.fx)) * 180.0 / PI;
            }

            // ── Elapsed time since system start ─────────────────────────
            auto totalElapsed = std::chrono::steady_clock::now() - startTime_;
            int totalSec = static_cast<int>(std::chrono::duration<double>(totalElapsed).count());
            int mins = totalSec / 60;
            int secs = totalSec % 60;
            std::string elapsedStr = std::to_string(mins) + "m " + std::to_string(secs) + "s";

            // ── Build consolidated status banner ────────────────────────
            Log::LogBlock blk(Log::timestamp() + "  System Status");
            blk.section("Runtime");
            blk.kv("Uptime", elapsedStr);
            blk.sep();
            blk.section("Orbbec (RGB)");
            blk.kvf("FPS", orbbec_.fps(), 1);
            blk.kvf("FOV", orbFovH, 1, " deg");
            blk.section("Prophesee (Event)");
            blk.kvf("Event rate", prophesee_.eventRate() / 1e6, 2, " M ev/s");
            blk.kvf("FOV", evtFovH, 1, " deg");
            blk.kv("Trig accepted", prophesee_.trigAccepted());
            blk.kv("Trig rejected", prophesee_.trigRejected());
            blk.sep();
            blk.section("Sync");
            blk.kv("OrbBuf", orbBuf_.size());
            blk.kv("EvsBuf", evsBuf_.size());
            blk.kv("PairQueue", pairQueueSize());
            blk.kv("Required color_idx - trigger_start_seq",
                   COLOR_IDX_TO_TRIGGER_START_OFFSET);
            blk.kv("Drift", std::to_string(drift) + " us");
            blk.kvf("AvgClockDiff", avgDiff, 1, " us");
            blk.kvf("MaxClockDiff", maxDiff, 1, " us");
            blk.sep();
            blk.section("Drops");
            blk.kv("OrbDrop", orbDropCount_);
            blk.kv("EvsSkip", evsDropCount_);
            blk.kv("PairQueueDrop", pairQueueDropCount_.load());

            if (orbBuf_.size() > MAX_LEAD || evsBuf_.size() > MAX_LEAD) {
                blk.sep();
                blk.kv("IMBALANCE", "ORB:" + std::to_string(orbBuf_.size())
                       + " EVS:" + std::to_string(evsBuf_.size()));
            }

            Log::banner(blk.title(), blk.body());

            pairCount_ = 0;
            lastMonitor = now;
        }

        if (!hasData) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}
