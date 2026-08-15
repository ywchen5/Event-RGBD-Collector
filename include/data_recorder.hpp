#pragma once

#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <deque>
#include <cstdint>
#include <chrono>
#include <filesystem>
#include <map>
#include <vector>

#include "sync_processor.hpp"

namespace H5 {
class CompType;
}

/**
 * @brief DataRecorder – asynchronously writes synced pairs to disk using
 *        the same directory layout as VISUAL_FRAMEWORK:
 *
 *        output/session_YYYYMMDD_HHMMSS_<uuid8>/
 *            event/
 *                000000.h5        – HDF5 structured array  {x:u2, y:u2, p:i2, t:i8}
 *                000001.h5           with attrs start_ts, end_ts
 *                …
 *            frame/
 *                000000_rgb.jpg   – native MJPG or JPEG quality 95 fallback
 *                000000_depth.png – lossless 16-bit PNG
 *                000001_rgb.jpg
 *                000001_depth.png
 *                …
 *
 *  Architecture (v3 – recorder-backpressure optimised):
 *    - A configurable HDF5 writer pool (four writers by default). Multiple
 *      writers are intended for A/B throughput tests and are enabled only
 *      when the linked HDF5 library reports thread-safe support.
 *    - Independent parallel image writers.
 *    - Contiguous uncompressed event datasets by default. This keeps the
 *      existing schema while removing gzip CPU and chunk-management cost.
 *    - Count- and byte-bounded queues, all-or-nothing pair drops, and
 *      periodic throughput/latency diagnostics.
 */
class DataRecorder {
public:
    enum class Hdf5StorageMode : uint8_t {
        Contiguous,
        Adaptive
    };

    enum class EnqueueResult : uint8_t {
        Accepted,
        NotRunning,
        Hdf5CountLimit,
        Hdf5ByteLimit,
        ImageCountLimit,
        ImageByteLimit
    };

    /**
     * @param outputRoot      Root output directory (default: ./output).
     * @param hdf5StorageMode Event dataset storage policy.
     * @param numHdf5Workers  Number of HDF5 writer threads (default: 4).
     * @param numImageWorkers Number of image writer threads.
     */
    explicit DataRecorder(const std::string &outputRoot = "./output",
                          Hdf5StorageMode hdf5StorageMode = Hdf5StorageMode::Contiguous,
                          int numHdf5Workers = 4,
                          int numImageWorkers = 6);
    ~DataRecorder();

    /// Start the writer threads.
    void start();

    /// Signal stop and wait for all queued items to flush.
    void stop();

    /// Enqueue a synced pair for writing.  Thread-safe.
    EnqueueResult enqueue(const SyncedPair &pair);

    /// Session directory path (available after start()).
    std::string sessionPath() const { return sessionPath_.string(); }

private:
    struct WriteTask {
        uint64_t                idx;
        OrbbecFrameData         orbbec;
        EventSliceData          events;
        uint64_t                eventCount = 0;
        int64_t                 eventStartTs = 0;
        int64_t                 eventEndTs = 0;
        uint64_t                seqNum = 0;
        int64_t                 clockDiffUs = 0;
        int64_t                 deltaOrbToEvsUs = 0;
        int64_t                 mappedColorTimestampUs = 0;
        int64_t                 mappedDepthTimestampUs = 0;
        int                     appliedRgbFrameOffset = 0;
        uint64_t                retainedEventBytes = 0;
        uint64_t                retainedImageBytes = 0;
    };

    struct Hdf5WriteSample {
        uint64_t events = 0;
        uint64_t rawBytes = 0;
        uint64_t fileBytes = 0;
        uint64_t fileCreateUs = 0;
        uint64_t datasetCreateUs = 0;
        uint64_t datasetWriteUs = 0;
        uint64_t finalizeUs = 0;
        uint64_t totalUs = 0;
        bool success = false;
    };

    struct ImageWriteSample {
        uint64_t rgbInputBytes = 0;
        uint64_t rgbFileBytes = 0;
        uint64_t depthFileBytes = 0;
        uint64_t rgbValidateUs = 0;
        uint64_t rgbConvertUs = 0;
        uint64_t rgbWriteUs = 0;
        uint64_t depthWriteUs = 0;
        uint64_t metadataWriteUs = 0;
        uint64_t totalUs = 0;
        bool rgbSuccess = false;
        bool depthSuccess = false;
        bool mjpgDirect = false;
        bool mjpgFallback = false;
    };

    struct MetadataRecord {
        uint64_t idx = 0;
        std::string imageLines;
        std::string csvRow;
    };

    // ── One sequential HDF5 writer ─────────────────────────────────────
    void hdf5WorkerLoop();
    Hdf5WriteSample writeEventHdf5(const WriteTask &task,
                                   const H5::CompType &eventType,
                                   const H5::CompType &memType);

    // ── Image writer pool (fully parallel) ─────────────────────────────
    void imageWorkerLoop();
    ImageWriteSample writeImages(const WriteTask &task);
    void submitMetadata(MetadataRecord record);

    // Session paths
    std::filesystem::path outputRoot_;
    std::filesystem::path sessionPath_;
    std::filesystem::path eventDir_;
    std::filesystem::path frameDir_;

    // HDF5 writer
    Hdf5StorageMode hdf5StorageMode_;
    int numHdf5Workers_;
    std::vector<std::thread> hdf5Workers_;
    std::deque<WriteTask> hdf5Queue_;
    std::mutex hdf5QueueMutex_;
    std::condition_variable hdf5QueueCv_;

    // Image thread pool
    int numImageWorkers_;
    std::vector<std::thread> imageWorkers_;
    std::deque<WriteTask> imageQueue_;
    std::mutex imageQueueMutex_;
    std::condition_variable imageQueueCv_;

    std::atomic<bool> stopRequested_{false};
    std::atomic<bool> running_{false};

    // Record index (monotonically increasing)
    std::atomic<uint64_t> recordIdx_{0};

    // ── Back-pressure stats ────────────────────────────────────────────
    std::atomic<uint64_t> acceptedPairs_{0};
    std::atomic<uint64_t> pairDrops_{0};
    std::atomic<uint64_t> hdf5Written_{0};
    std::atomic<uint64_t> hdf5Errors_{0};
    std::atomic<uint64_t> imageWritten_{0};
    std::atomic<uint64_t> imageErrors_{0};
    std::atomic<uint64_t> mjpgDirectWritten_{0};
    std::atomic<uint64_t> mjpgFallbackWritten_{0};
    std::atomic<uint64_t> mjpgInvalidFrames_{0};
    std::atomic<uint64_t> hdf5CountDrops_{0};
    std::atomic<uint64_t> hdf5ByteDrops_{0};
    std::atomic<uint64_t> imageCountDrops_{0};
    std::atomic<uint64_t> imageByteDrops_{0};
    uint64_t hdf5QueueBytes_ = 0;
    uint64_t imageQueueBytes_ = 0;
    std::atomic<uint64_t> hdf5QueuePeakBytes_{0};
    std::atomic<uint64_t> imageQueuePeakBytes_{0};
    std::atomic<uint64_t> hdf5QueuePeakDepth_{0};
    std::atomic<uint64_t> imageQueuePeakDepth_{0};
    std::chrono::steady_clock::time_point lastDropWarnTime_;
    std::mutex dropWarnMutex_;

    std::mutex enqueueMutex_;
    std::mutex statsMutex_;
    std::mutex statsLogMutex_;
    std::vector<Hdf5WriteSample> pendingHdf5Samples_;
    std::vector<ImageWriteSample> pendingImageSamples_;
    std::chrono::steady_clock::time_point lastStatsTime_;

    enum class MjpgDirectState : uint8_t {
        Unverified,
        Enabled,
        Disabled
    };
    std::atomic<MjpgDirectState> mjpgDirectState_{MjpgDirectState::Unverified};
    std::mutex mjpgValidationMutex_;

    // Image files are written in parallel and therefore finish out of order.
    // Hold completed metadata by index and only append the longest contiguous
    // prefix so the text files remain chronological.
    std::mutex metadataMutex_;
    std::map<uint64_t, MetadataRecord> pendingMetadata_;
    uint64_t nextMetadataIdx_ = 0;
    bool metadataHeaderWritten_ = false;

    // At most 1 drop-warning per second
    void emitDropWarning(EnqueueResult reason, size_t queueDepth, uint64_t queueBytes);
    void maybeLogStats(bool force = false);

    static uint64_t retainedEventBytes(const EventSliceData &events);
    static uint64_t retainedImageBytes(const OrbbecFrameData &orbbec);
    static size_t jpegPayloadSize(const std::vector<uint8_t> &data);
    static bool hasJpegMarker(const uint8_t *data, size_t size, uint8_t marker);
    bool ensureMjpgDirectValidated(const OrbbecFrameData &orbbec,
                                   size_t payloadSize,
                                   uint64_t &validationUs);
    static const char *storageModeName(Hdf5StorageMode mode);
    static const char *enqueueResultName(EnqueueResult result);

    static constexpr size_t MAX_HDF5_QUEUE  = 256;
    static constexpr size_t MAX_IMAGE_QUEUE = 400;
    static constexpr uint64_t MAX_HDF5_QUEUE_BYTES = 3ULL * 1024 * 1024 * 1024;
    static constexpr uint64_t MAX_IMAGE_QUEUE_BYTES = 2ULL * 1024 * 1024 * 1024;
    static constexpr std::chrono::seconds STATS_INTERVAL{30};
};
