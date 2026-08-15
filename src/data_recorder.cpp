#include "data_recorder.hpp"
#include "logger.hpp"

#include <iostream>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <random>
#include <algorithm>
#include <numeric>

// OpenCV for image writing
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

// HDF5 C++ API
#include <H5Cpp.h>
#include <fstream>

namespace {

void updatePeak(std::atomic<uint64_t> &peak, uint64_t value) {
    uint64_t observed = peak.load(std::memory_order_relaxed);
    while (observed < value &&
           !peak.compare_exchange_weak(observed, value, std::memory_order_relaxed)) {
    }
}

uint64_t elapsedUs(std::chrono::steady_clock::time_point begin,
                   std::chrono::steady_clock::time_point end) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count());
}

} // namespace

// ============================================================================
//  Construction / Destruction
// ============================================================================

DataRecorder::DataRecorder(const std::string &outputRoot,
                           Hdf5StorageMode hdf5StorageMode,
                           int numHdf5Workers,
                           int numImageWorkers)
    : outputRoot_(outputRoot)
    , hdf5StorageMode_(hdf5StorageMode)
    , numHdf5Workers_(std::max(1, numHdf5Workers))
    , numImageWorkers_(numImageWorkers)
{
}

DataRecorder::~DataRecorder() {
    stop();
}

// ============================================================================
//  Thread management
// ============================================================================

void DataRecorder::start() {
    if (running_.load()) return;

    // ── Create session directory ────────────────────────────────────────
    auto now = std::chrono::system_clock::now();
    auto tt  = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &tt);
#else
    localtime_r(&tt, &tm);
#endif

    std::ostringstream tss;
    tss << std::put_time(&tm, "%Y%m%d_%H%M%S");

    // 8-char random hex id (like Python uuid4()[:8])
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<uint32_t> dist(0, 0xFFFFFFFF);
    std::ostringstream idss;
    idss << std::hex << std::setfill('0') << std::setw(8) << dist(gen);

    std::string sessionName = "session_" + tss.str() + "_" + idss.str();
    sessionPath_ = outputRoot_ / sessionName;
    eventDir_    = sessionPath_ / "event";
    frameDir_    = sessionPath_ / "frame";

    std::filesystem::create_directories(eventDir_);
    std::filesystem::create_directories(frameDir_);

    Log::info("Recorder", "Session folder: " + sessionPath_.string());

    // ── Launch thread pools ─────────────────────────────────────────────
    stopRequested_.store(false);
    running_.store(true);
    recordIdx_.store(0);
    acceptedPairs_.store(0);
    pairDrops_.store(0);
    hdf5Written_.store(0);
    hdf5Errors_.store(0);
    imageWritten_.store(0);
    imageErrors_.store(0);
    mjpgDirectWritten_.store(0);
    mjpgFallbackWritten_.store(0);
    mjpgInvalidFrames_.store(0);
    hdf5CountDrops_.store(0);
    hdf5ByteDrops_.store(0);
    imageCountDrops_.store(0);
    imageByteDrops_.store(0);
    hdf5QueueBytes_ = 0;
    imageQueueBytes_ = 0;
    hdf5QueuePeakBytes_.store(0);
    imageQueuePeakBytes_.store(0);
    hdf5QueuePeakDepth_.store(0);
    imageQueuePeakDepth_.store(0);
    {
        std::lock_guard<std::mutex> lk(statsMutex_);
        pendingHdf5Samples_.clear();
        pendingImageSamples_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(metadataMutex_);
        pendingMetadata_.clear();
        nextMetadataIdx_ = 0;
        metadataHeaderWritten_ = false;
    }
    mjpgDirectState_.store(MjpgDirectState::Unverified);
    lastDropWarnTime_ = std::chrono::steady_clock::now();
    lastStatsTime_ = lastDropWarnTime_;

    hbool_t hdf5Threadsafe = false;
    const herr_t threadSafeStatus = H5is_library_threadsafe(&hdf5Threadsafe);
    if (numHdf5Workers_ > 1 && (threadSafeStatus < 0 || !hdf5Threadsafe)) {
        Log::warn("Recorder", "Linked HDF5 library is not thread-safe; "
                  "falling back to 1 HDF5 writer.");
        numHdf5Workers_ = 1;
    }

    hdf5Workers_.reserve(numHdf5Workers_);
    for (int i = 0; i < numHdf5Workers_; ++i) {
        hdf5Workers_.emplace_back(&DataRecorder::hdf5WorkerLoop, this);
    }

    imageWorkers_.reserve(numImageWorkers_);
    for (int i = 0; i < numImageWorkers_; ++i) {
        imageWorkers_.emplace_back(&DataRecorder::imageWorkerLoop, this);
    }

    Log::info("Recorder", "Started with " + std::to_string(numHdf5Workers_)
             + " HDF5 + "
             + std::to_string(numImageWorkers_) + " image writer threads. HDF5 storage="
             + storageModeName(hdf5StorageMode_) + ", library_threadsafe="
             + ((threadSafeStatus >= 0 && hdf5Threadsafe) ? "true" : "false") + ".");
}

void DataRecorder::stop() {
    if (!running_.load()) return;

    {
        std::scoped_lock lock(hdf5QueueMutex_, imageQueueMutex_);
        Log::info("Recorder", "Stopping - flushing " + std::to_string(hdf5Queue_.size())
             + " HDF5 (" + std::to_string(hdf5QueueBytes_ / (1024 * 1024))
             + " MiB retained) + " + std::to_string(imageQueue_.size())
             + " image items...");
    }

    stopRequested_.store(true);
    hdf5QueueCv_.notify_all();
    imageQueueCv_.notify_all();

    for (auto &w : hdf5Workers_) {
        if (w.joinable()) w.join();
    }
    hdf5Workers_.clear();

    for (auto &w : imageWorkers_) {
        if (w.joinable()) w.join();
    }
    imageWorkers_.clear();

    {
        std::lock_guard<std::mutex> lk(metadataMutex_);
        if (!pendingMetadata_.empty()) {
            Log::error("Recorder", "Ordered metadata flush stopped with "
                       + std::to_string(pendingMetadata_.size())
                       + " record(s) waiting at idx="
                       + std::to_string(nextMetadataIdx_) + ".");
        }
    }

    running_.store(false);
    maybeLogStats(true);

    Log::info("Recorder", "Stopped. Accepted=" + std::to_string(acceptedPairs_.load())
             + " HDF5-written=" + std::to_string(hdf5Written_.load())
             + " Image-written=" + std::to_string(imageWritten_.load())
             + " HDF5-errors=" + std::to_string(hdf5Errors_.load())
             + " Image-errors=" + std::to_string(imageErrors_.load())
             + " MJPG-direct=" + std::to_string(mjpgDirectWritten_.load())
             + " MJPG-fallback=" + std::to_string(mjpgFallbackWritten_.load())
             + " MJPG-invalid=" + std::to_string(mjpgInvalidFrames_.load())
             + " Pair-drops=" + std::to_string(pairDrops_.load())
             + " {h5_count=" + std::to_string(hdf5CountDrops_.load())
             + ", h5_bytes=" + std::to_string(hdf5ByteDrops_.load())
             + ", image_count=" + std::to_string(imageCountDrops_.load())
             + ", image_bytes=" + std::to_string(imageByteDrops_.load()) + "}.");
}

// ============================================================================
//  Drop warning (throttled: max 1 per second)
// ============================================================================

void DataRecorder::emitDropWarning(EnqueueResult reason, size_t queueDepth,
                                   uint64_t queueBytes) {
    std::lock_guard<std::mutex> lk(dropWarnMutex_);
    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::seconds>(now - lastDropWarnTime_).count() >= 1) {
        lastDropWarnTime_ = now;
        Log::warn("Recorder", std::string(enqueueResultName(reason))
                 + " (depth=" + std::to_string(queueDepth)
                 + ", retained=" + std::to_string(queueBytes / (1024 * 1024))
                 + " MiB), dropping complete synced pair. Pair-drops="
                 + std::to_string(pairDrops_.load()));
    }
}

// ============================================================================
//  Queue accounting and diagnostics
// ============================================================================

uint64_t DataRecorder::retainedEventBytes(const EventSliceData &events) {
    return events.events
        ? static_cast<uint64_t>(events.events->capacity()) * sizeof(CdEvent)
        : 0;
}

uint64_t DataRecorder::retainedImageBytes(const OrbbecFrameData &orbbec) {
    return static_cast<uint64_t>(orbbec.colorData.capacity()) * sizeof(uint8_t)
         + static_cast<uint64_t>(orbbec.depthData.capacity()) * sizeof(uint16_t);
}

size_t DataRecorder::jpegPayloadSize(const std::vector<uint8_t> &data) {
    if (data.size() < 4 || data[0] != 0xFF || data[1] != 0xD8) return 0;

    // Orbbec notes that MJPG frames may contain a few alignment bytes after
    // EOI. Search a conservative tail window and write only through FF D9.
    const size_t searchBegin = data.size() > 1024 ? data.size() - 1024 : 2;
    for (size_t i = data.size() - 1; i > searchBegin; --i) {
        if (data[i - 1] == 0xFF && data[i] == 0xD9) return i + 1;
    }
    return 0;
}

bool DataRecorder::hasJpegMarker(const uint8_t *data, size_t size, uint8_t marker) {
    if (!data || size < 4) return false;
    for (size_t i = 2; i + 1 < size; ++i) {
        if (data[i] != 0xFF) continue;
        const uint8_t code = data[i + 1];
        if (code == marker) return true;
        // Quantization and Huffman tables must precede scan data. Do not scan
        // compressed entropy bytes for marker-like sequences.
        if (code == 0xDA) return false;
    }
    return false;
}

bool DataRecorder::ensureMjpgDirectValidated(const OrbbecFrameData &orbbec,
                                             size_t payloadSize,
                                             uint64_t &validationUs) {
    MjpgDirectState state = mjpgDirectState_.load(std::memory_order_acquire);
    if (state == MjpgDirectState::Enabled) return true;
    if (state == MjpgDirectState::Disabled) return false;

    std::lock_guard<std::mutex> lk(mjpgValidationMutex_);
    state = mjpgDirectState_.load(std::memory_order_relaxed);
    if (state == MjpgDirectState::Enabled) return true;
    if (state == MjpgDirectState::Disabled) return false;

    const auto validationStart = std::chrono::steady_clock::now();
    bool valid = payloadSize > 0;
    std::string reason;
    if (!valid) {
        reason = "missing SOI/EOI";
    } else if (!hasJpegMarker(orbbec.colorData.data(), payloadSize, 0xDB)) {
        valid = false;
        reason = "missing DQT marker";
    } else if (!hasJpegMarker(orbbec.colorData.data(), payloadSize, 0xC4)) {
        valid = false;
        reason = "missing DHT marker";
    }

    cv::Mat decoded;
    if (valid) {
        cv::Mat encoded(1, static_cast<int>(payloadSize), CV_8UC1,
                        const_cast<uint8_t *>(orbbec.colorData.data()));
        decoded = cv::imdecode(encoded, cv::IMREAD_COLOR);
        if (decoded.empty() ||
            decoded.cols != static_cast<int>(orbbec.colorWidth) ||
            decoded.rows != static_cast<int>(orbbec.colorHeight)) {
            valid = false;
            reason = "first-frame decode or dimension check failed";
        }
    }
    validationUs += elapsedUs(validationStart, std::chrono::steady_clock::now());

    if (valid) {
        mjpgDirectState_.store(MjpgDirectState::Enabled, std::memory_order_release);
        Log::info("Recorder", "MJPG direct-save enabled after JPEG marker and "
                  "decode validation (" + std::to_string(orbbec.colorWidth) + "x"
                  + std::to_string(orbbec.colorHeight) + ", payload="
                  + std::to_string(payloadSize) + " bytes).");
    } else {
        mjpgDirectState_.store(MjpgDirectState::Disabled, std::memory_order_release);
        Log::warn("Recorder", "MJPG direct-save disabled: " + reason
                  + ". Falling back to decode + JPEG encode.");
    }
    return valid;
}

const char *DataRecorder::storageModeName(Hdf5StorageMode mode) {
    return mode == Hdf5StorageMode::Adaptive ? "adaptive" : "contiguous";
}

const char *DataRecorder::enqueueResultName(EnqueueResult result) {
    switch (result) {
    case EnqueueResult::Accepted: return "accepted";
    case EnqueueResult::NotRunning: return "recorder_not_running";
    case EnqueueResult::Hdf5CountLimit: return "hdf5_count_limit";
    case EnqueueResult::Hdf5ByteLimit: return "hdf5_byte_limit";
    case EnqueueResult::ImageCountLimit: return "image_count_limit";
    case EnqueueResult::ImageByteLimit: return "image_byte_limit";
    }
    return "unknown";
}

void DataRecorder::maybeLogStats(bool force) {
    std::lock_guard<std::mutex> reportLock(statsLogMutex_);
    const auto now = std::chrono::steady_clock::now();
    const auto window = now - lastStatsTime_;
    if (!force && window < STATS_INTERVAL) return;
    const double windowSec = std::max(
        1e-6, std::chrono::duration<double>(window).count());
    lastStatsTime_ = now;

    std::vector<Hdf5WriteSample> samples;
    std::vector<ImageWriteSample> imageSamples;
    {
        std::lock_guard<std::mutex> lk(statsMutex_);
        samples.swap(pendingHdf5Samples_);
        imageSamples.swap(pendingImageSamples_);
    }

    uint64_t events = 0;
    uint64_t fileBytes = 0;
    uint64_t fileCreateUs = 0;
    uint64_t datasetCreateUs = 0;
    uint64_t datasetWriteUs = 0;
    uint64_t finalizeUs = 0;
    std::vector<uint64_t> latencies;
    latencies.reserve(samples.size());
    for (const auto &sample : samples) {
        if (!sample.success) continue;
        events += sample.events;
        fileBytes += sample.fileBytes;
        fileCreateUs += sample.fileCreateUs;
        datasetCreateUs += sample.datasetCreateUs;
        datasetWriteUs += sample.datasetWriteUs;
        finalizeUs += sample.finalizeUs;
        latencies.push_back(sample.totalUs);
    }
    std::sort(latencies.begin(), latencies.end());
    const auto percentileMs = [&latencies](double q) {
        if (latencies.empty()) return 0.0;
        const size_t idx = static_cast<size_t>((latencies.size() - 1) * q);
        return latencies[idx] / 1000.0;
    };
    const double sampleCount = static_cast<double>(latencies.size());

    size_t hdfDepth = 0;
    size_t imageDepth = 0;
    uint64_t hdfBytes = 0;
    uint64_t imageBytes = 0;
    {
        std::scoped_lock lock(hdf5QueueMutex_, imageQueueMutex_);
        hdfDepth = hdf5Queue_.size();
        imageDepth = imageQueue_.size();
        hdfBytes = hdf5QueueBytes_;
        imageBytes = imageQueueBytes_;
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "mode=" << storageModeName(hdf5StorageMode_)
        << " h5_workers=" << numHdf5Workers_
        << " window=" << windowSec << "s"
        << " h5=" << latencies.size() << " (" << latencies.size() / windowSec << "/s)"
        << " events=" << events / windowSec / 1e6 << " Mev/s"
        << " disk=" << fileBytes / windowSec / (1024.0 * 1024.0) << " MiB/s"
        << " latency_ms(avg/p95/p99/max)=";
    if (sampleCount > 0) {
        const uint64_t totalLatency = std::accumulate(
            latencies.begin(), latencies.end(), uint64_t{0});
        oss << totalLatency / sampleCount / 1000.0 << "/"
            << percentileMs(0.95) << "/" << percentileMs(0.99) << "/"
            << latencies.back() / 1000.0;
    } else {
        oss << "0/0/0/0";
    }
    oss << " phases_ms(create/dataset/write/finalize)=";
    if (sampleCount > 0) {
        oss << fileCreateUs / sampleCount / 1000.0 << "/"
            << datasetCreateUs / sampleCount / 1000.0 << "/"
            << datasetWriteUs / sampleCount / 1000.0 << "/"
            << finalizeUs / sampleCount / 1000.0;
    } else {
        oss << "0/0/0/0";
    }
    oss << " queue_h5=" << hdfDepth << "/" << hdf5QueuePeakDepth_.load()
        << " (" << hdfBytes / (1024 * 1024) << "/"
        << hdf5QueuePeakBytes_.load() / (1024 * 1024) << " MiB)"
        << " queue_img=" << imageDepth << "/" << imageQueuePeakDepth_.load()
        << " (" << imageBytes / (1024 * 1024) << "/"
        << imageQueuePeakBytes_.load() / (1024 * 1024) << " MiB)"
        << " accepted=" << acceptedPairs_.load()
        << " drops=" << pairDrops_.load()
        << " errors=" << hdf5Errors_.load();
    Log::info("RecorderPerf", oss.str());

    uint64_t rgbBytes = 0;
    uint64_t depthBytes = 0;
    uint64_t rgbValidateUs = 0;
    uint64_t rgbConvertUs = 0;
    uint64_t rgbWriteUs = 0;
    uint64_t depthWriteUs = 0;
    uint64_t metadataWriteUs = 0;
    uint64_t directCount = 0;
    uint64_t fallbackCount = 0;
    uint64_t windowErrors = 0;
    std::vector<uint64_t> imageLatencies;
    imageLatencies.reserve(imageSamples.size());
    for (const auto &sample : imageSamples) {
        rgbBytes += sample.rgbFileBytes;
        depthBytes += sample.depthFileBytes;
        rgbValidateUs += sample.rgbValidateUs;
        rgbConvertUs += sample.rgbConvertUs;
        rgbWriteUs += sample.rgbWriteUs;
        depthWriteUs += sample.depthWriteUs;
        metadataWriteUs += sample.metadataWriteUs;
        directCount += sample.mjpgDirect ? 1 : 0;
        fallbackCount += sample.mjpgFallback ? 1 : 0;
        windowErrors += (!sample.rgbSuccess || !sample.depthSuccess) ? 1 : 0;
        imageLatencies.push_back(sample.totalUs);
    }
    std::sort(imageLatencies.begin(), imageLatencies.end());
    const auto imagePercentileMs = [&imageLatencies](double q) {
        if (imageLatencies.empty()) return 0.0;
        const size_t idx = static_cast<size_t>((imageLatencies.size() - 1) * q);
        return imageLatencies[idx] / 1000.0;
    };
    const double imageCount = static_cast<double>(imageSamples.size());

    std::ostringstream imageOss;
    imageOss << std::fixed << std::setprecision(2)
             << "window=" << windowSec << "s"
             << " tasks=" << imageSamples.size() << " ("
             << imageSamples.size() / windowSec << "/s)"
             << " mjpg_direct/fallback=" << directCount << "/" << fallbackCount
             << " disk_rgb/depth=" << rgbBytes / windowSec / (1024.0 * 1024.0)
             << "/" << depthBytes / windowSec / (1024.0 * 1024.0) << " MiB/s"
             << " latency_ms(avg/p95/p99/max)=";
    if (imageCount > 0) {
        const uint64_t totalLatency = std::accumulate(
            imageLatencies.begin(), imageLatencies.end(), uint64_t{0});
        imageOss << totalLatency / imageCount / 1000.0 << "/"
                 << imagePercentileMs(0.95) << "/" << imagePercentileMs(0.99)
                 << "/" << imageLatencies.back() / 1000.0;
    } else {
        imageOss << "0/0/0/0";
    }
    imageOss << " phases_ms(validate/convert/rgb_write/depth/meta)=";
    if (imageCount > 0) {
        imageOss << rgbValidateUs / imageCount / 1000.0 << "/"
                 << rgbConvertUs / imageCount / 1000.0 << "/"
                 << rgbWriteUs / imageCount / 1000.0 << "/"
                 << depthWriteUs / imageCount / 1000.0 << "/"
                 << metadataWriteUs / imageCount / 1000.0;
    } else {
        imageOss << "0/0/0/0/0";
    }
    imageOss << " window_errors=" << windowErrors
             << " total_errors=" << imageErrors_.load();
    Log::info("ImagePerf", imageOss.str());
}

// ============================================================================
//  Enqueue – capacity is checked before copying the RGB-D payload
// ============================================================================

DataRecorder::EnqueueResult DataRecorder::enqueue(const SyncedPair &pair) {
    if (!running_.load() || stopRequested_.load()) return EnqueueResult::NotRunning;

    // Serialize producers so capacity cannot be claimed twice while the large
    // RGB-D payload is copied outside the queue locks. Consumers can only make
    // more room during this interval.
    std::lock_guard<std::mutex> producerLock(enqueueMutex_);
    if (!running_.load() || stopRequested_.load()) return EnqueueResult::NotRunning;

    const uint64_t eventBytes = retainedEventBytes(pair.events);
    const uint64_t imageBytes = retainedImageBytes(pair.orbbec);

    EnqueueResult result = EnqueueResult::Accepted;
    size_t fullDepth = 0;
    uint64_t fullBytes = 0;
    {
        std::scoped_lock lock(hdf5QueueMutex_, imageQueueMutex_);
        if (hdf5Queue_.size() >= MAX_HDF5_QUEUE) {
            result = EnqueueResult::Hdf5CountLimit;
            fullDepth = hdf5Queue_.size();
            fullBytes = hdf5QueueBytes_;
        } else if (hdf5QueueBytes_ + eventBytes > MAX_HDF5_QUEUE_BYTES) {
            result = EnqueueResult::Hdf5ByteLimit;
            fullDepth = hdf5Queue_.size();
            fullBytes = hdf5QueueBytes_;
        } else if (imageQueue_.size() >= MAX_IMAGE_QUEUE) {
            result = EnqueueResult::ImageCountLimit;
            fullDepth = imageQueue_.size();
            fullBytes = imageQueueBytes_;
        } else if (imageQueueBytes_ + imageBytes > MAX_IMAGE_QUEUE_BYTES) {
            result = EnqueueResult::ImageByteLimit;
            fullDepth = imageQueue_.size();
            fullBytes = imageQueueBytes_;
        }
    }

    if (result != EnqueueResult::Accepted) {
        pairDrops_.fetch_add(1);
        if (result == EnqueueResult::Hdf5CountLimit) hdf5CountDrops_.fetch_add(1);
        if (result == EnqueueResult::Hdf5ByteLimit) hdf5ByteDrops_.fetch_add(1);
        if (result == EnqueueResult::ImageCountLimit) imageCountDrops_.fetch_add(1);
        if (result == EnqueueResult::ImageByteLimit) imageByteDrops_.fetch_add(1);
        emitDropWarning(result, fullDepth, fullBytes);
        maybeLogStats();
        return result;
    }

    // Only accepted pairs receive an on-disk index. Keeping the recorded
    // sequence contiguous lets the ordered metadata committer make progress
    // even when Recorder backpressure intentionally drops a whole pair.
    const uint64_t idx = recordIdx_.fetch_add(1);

    WriteTask hdf5Task;
    hdf5Task.idx = idx;
    hdf5Task.events = pair.events;      // shared immutable event payload
    hdf5Task.eventCount = pair.events.eventCount();
    hdf5Task.eventStartTs = pair.events.startTs;
    hdf5Task.eventEndTs = pair.events.endTs;
    hdf5Task.retainedEventBytes = eventBytes;

    WriteTask imgTask;
    imgTask.idx = idx;
    imgTask.orbbec = pair.orbbec;       // the only large payload copy
    imgTask.eventCount = hdf5Task.eventCount;
    imgTask.eventStartTs = hdf5Task.eventStartTs;
    imgTask.eventEndTs = hdf5Task.eventEndTs;
    imgTask.retainedImageBytes = retainedImageBytes(imgTask.orbbec);
    imgTask.events.startTs = pair.events.startTs;
    imgTask.events.endTs = pair.events.endTs;
    imgTask.events.triggerStartSeq = pair.events.triggerStartSeq;
    imgTask.events.triggerEndSeq = pair.events.triggerEndSeq;
    imgTask.events.sliceSeq = pair.events.sliceSeq;
    imgTask.events.triggerStartHostReceiptUs = pair.events.triggerStartHostReceiptUs;
    imgTask.events.triggerEndHostReceiptUs = pair.events.triggerEndHostReceiptUs;
    imgTask.events.valid = pair.events.valid;
    imgTask.seqNum = pair.seqNum;
    imgTask.clockDiffUs = pair.clockDiffUs;
    imgTask.deltaOrbToEvsUs = pair.deltaOrbToEvsUs;
    imgTask.mappedColorTimestampUs = pair.mappedColorTimestampUs;
    imgTask.mappedDepthTimestampUs = pair.mappedDepthTimestampUs;
    imgTask.appliedRgbFrameOffset = pair.appliedRgbFrameOffset;
    // imgTask event payload remains null: image/CSV metadata does not need it.

    {
        std::scoped_lock lock(hdf5QueueMutex_, imageQueueMutex_);
        hdf5QueueBytes_ += hdf5Task.retainedEventBytes;
        imageQueueBytes_ += imgTask.retainedImageBytes;
        hdf5Queue_.push_back(std::move(hdf5Task));
        imageQueue_.push_back(std::move(imgTask));
        updatePeak(hdf5QueuePeakDepth_, hdf5Queue_.size());
        updatePeak(imageQueuePeakDepth_, imageQueue_.size());
        updatePeak(hdf5QueuePeakBytes_, hdf5QueueBytes_);
        updatePeak(imageQueuePeakBytes_, imageQueueBytes_);
    }
    acceptedPairs_.fetch_add(1);

    hdf5QueueCv_.notify_one();
    imageQueueCv_.notify_one();
    maybeLogStats();
    return EnqueueResult::Accepted;
}

// ============================================================================
//  HDF5 worker loop
// ============================================================================

void DataRecorder::hdf5WorkerLoop() {
    // These HDF5 type descriptors are identical for every file. Constructing
    // them once also removes per-pair HDF5 metadata calls from the hot path.
    H5::CompType eventType(sizeof(uint16_t) * 2 + sizeof(int16_t) + sizeof(int64_t));
    size_t packedOffset = 0;
    eventType.insertMember("x", packedOffset, H5::PredType::NATIVE_UINT16);
    packedOffset += sizeof(uint16_t);
    eventType.insertMember("y", packedOffset, H5::PredType::NATIVE_UINT16);
    packedOffset += sizeof(uint16_t);
    eventType.insertMember("p", packedOffset, H5::PredType::NATIVE_INT16);
    packedOffset += sizeof(int16_t);
    eventType.insertMember("t", packedOffset, H5::PredType::NATIVE_INT64);

    H5::CompType memType(sizeof(CdEvent));
    memType.insertMember("x", offsetof(CdEvent, x), H5::PredType::NATIVE_UINT16);
    memType.insertMember("y", offsetof(CdEvent, y), H5::PredType::NATIVE_UINT16);
    memType.insertMember("p", offsetof(CdEvent, p), H5::PredType::NATIVE_INT16);
    memType.insertMember("t", offsetof(CdEvent, t), H5::PredType::NATIVE_INT64);

    while (true) {
        WriteTask task;
        {
            std::unique_lock<std::mutex> lk(hdf5QueueMutex_);
            hdf5QueueCv_.wait(lk, [this] {
                return !hdf5Queue_.empty() || stopRequested_.load();
            });

            if (hdf5Queue_.empty() && stopRequested_.load()) return;
            if (hdf5Queue_.empty()) continue;

            task = std::move(hdf5Queue_.front());
            hdf5Queue_.pop_front();
            hdf5QueueBytes_ -= task.retainedEventBytes;
        }

        Hdf5WriteSample sample = writeEventHdf5(task, eventType, memType);
        if (sample.success) {
            hdf5Written_.fetch_add(1);
        } else {
            hdf5Errors_.fetch_add(1);
        }
        {
            std::lock_guard<std::mutex> lk(statsMutex_);
            pendingHdf5Samples_.push_back(sample);
        }
    }
}

// ============================================================================
//  Image worker loop
// ============================================================================

void DataRecorder::imageWorkerLoop() {
    while (true) {
        WriteTask task;
        {
            std::unique_lock<std::mutex> lk(imageQueueMutex_);
            imageQueueCv_.wait(lk, [this] {
                return !imageQueue_.empty() || stopRequested_.load();
            });

            if (imageQueue_.empty() && stopRequested_.load()) return;
            if (imageQueue_.empty()) continue;

            task = std::move(imageQueue_.front());
            imageQueue_.pop_front();
            imageQueueBytes_ -= task.retainedImageBytes;
        }

        ImageWriteSample sample = writeImages(task);
        if (!sample.rgbSuccess || !sample.depthSuccess) {
            imageErrors_.fetch_add(1);
        }
        if (sample.mjpgDirect) mjpgDirectWritten_.fetch_add(1);
        if (sample.mjpgFallback) mjpgFallbackWritten_.fetch_add(1);
        {
            std::lock_guard<std::mutex> lk(statsMutex_);
            pendingImageSamples_.push_back(sample);
        }
        imageWritten_.fetch_add(1);
    }
}

// ============================================================================
//  HDF5 event writing (contiguous by default; adaptive optional)
// ============================================================================

DataRecorder::Hdf5WriteSample DataRecorder::writeEventHdf5(
    const WriteTask &task, const H5::CompType &eventType,
    const H5::CompType &memType) {
    Hdf5WriteSample sample;
    sample.events = task.events.eventCount();
    sample.rawBytes = sample.events * (sizeof(uint16_t) * 2 + sizeof(int16_t) + sizeof(int64_t));
    const auto totalStart = std::chrono::steady_clock::now();

    std::ostringstream oss;
    oss << std::setfill('0') << std::setw(6) << task.idx;
    std::string idxStr = oss.str();

    // (no local image flags needed in HDF5 writer)

    try {
        std::string h5Path = (eventDir_ / (idxStr + ".h5")).string();

        hsize_t nEvents = task.events.eventCount();
        hsize_t dims[1] = {nEvents};
        H5::DataSpace dataspace(1, dims);

        // The default property list produces a contiguous, uncompressed
        // fixed-size dataset. Adaptive mode is retained for A/B comparison
        // and backward-equivalent storage behaviour.
        H5::DSetCreatPropList plist;
        if (hdf5StorageMode_ == Hdf5StorageMode::Adaptive && nEvents > 0) {
            hsize_t chunkSize;
            if (nEvents <= 100000) {
                chunkSize = std::min(nEvents, hsize_t(8192));
                plist.setChunk(1, &chunkSize);
                plist.setDeflate(4);
            } else if (nEvents <= 500000) {
                chunkSize = std::min(nEvents, hsize_t(32768));
                plist.setChunk(1, &chunkSize);
                plist.setDeflate(1);
            } else {
                // No compression, but keep the legacy chunked layout.
                chunkSize = std::min(nEvents, hsize_t(65536));
                plist.setChunk(1, &chunkSize);
            }
        }

        auto phaseStart = std::chrono::steady_clock::now();
        H5::H5File file(h5Path, H5F_ACC_TRUNC);
        auto phaseEnd = std::chrono::steady_clock::now();
        sample.fileCreateUs = elapsedUs(phaseStart, phaseEnd);

        phaseStart = phaseEnd;
        H5::DataSet dataset = file.createDataSet("events", eventType, dataspace, plist);
        phaseEnd = std::chrono::steady_clock::now();
        sample.datasetCreateUs = elapsedUs(phaseStart, phaseEnd);

        phaseStart = phaseEnd;
        if (nEvents > 0) {
            dataset.write(task.events.eventData(), memType);
        }
        phaseEnd = std::chrono::steady_clock::now();
        sample.datasetWriteUs = elapsedUs(phaseStart, phaseEnd);

        phaseStart = phaseEnd;
        // Attributes are stored on the file, matching the existing schema.
        {
            H5::DataSpace attrSpace(H5S_SCALAR);
            auto attrType = H5::PredType::NATIVE_INT64;

            int64_t startTs = task.events.startTs;
            int64_t endTs   = task.events.endTs;

            H5::Attribute a1 = file.createAttribute("start_ts", attrType, attrSpace);
            a1.write(attrType, &startTs);

            H5::Attribute a2 = file.createAttribute("end_ts", attrType, attrSpace);
            a2.write(attrType, &endTs);
        }

        dataset.close();
        file.close();
        phaseEnd = std::chrono::steady_clock::now();
        sample.finalizeUs = elapsedUs(phaseStart, phaseEnd);
        sample.fileBytes = std::filesystem::file_size(h5Path);
        sample.success = true;
    }
    catch (const H5::Exception &e) {
        Log::error("Recorder", "HDF5 error for " + idxStr + ": " + e.getDetailMsg());
    }
    catch (const std::exception &e) {
        Log::error("Recorder", "Event write error for " + idxStr + ": " + e.what());
    }

    sample.totalUs = elapsedUs(totalStart, std::chrono::steady_clock::now());
    return sample;
}

// ============================================================================
//  Image writing (RGB JPEG + Depth PNG) – no mutex needed
// ============================================================================

void DataRecorder::submitMetadata(MetadataRecord record) {
    std::lock_guard<std::mutex> lock(metadataMutex_);
    const uint64_t submittedIdx = record.idx;
    const auto inserted = pendingMetadata_.emplace(submittedIdx, std::move(record));
    if (!inserted.second) {
        Log::error("Recorder", "Duplicate image metadata idx="
                   + std::to_string(submittedIdx) + ".");
        return;
    }

    if (pendingMetadata_.find(nextMetadataIdx_) == pendingMetadata_.end()) return;

    const std::filesystem::path imagesPath = frameDir_ / "images.txt";
    const std::filesystem::path csvPath = frameDir_ / "sync_timestamps.csv";
    std::ofstream imagesOfs(imagesPath.string(), std::ios::app);
    std::ofstream csvOfs(csvPath.string(), std::ios::app);
    if (!imagesOfs || !csvOfs) {
        if (!imagesOfs) {
            Log::error("Recorder", "Failed to open images.txt for ordered append: "
                       + imagesPath.string());
        }
        if (!csvOfs) {
            Log::error("Recorder", "Failed to open sync_timestamps.csv for ordered append: "
                       + csvPath.string());
        }
        return;
    }

    if (!metadataHeaderWritten_) {
        csvOfs << "idx,seq_num,rgb_file,depth_file,"
               << "color_idx,depth_idx,raw_color_idx,raw_depth_idx,orbbec_produced_seq,"
               << "event_slice_seq,event_trigger_start_seq,event_trigger_end_seq,event_count,"
               << "applied_rgb_frame_offset,"
               << "orbbec_host_arrival_us,event_trigger_start_host_us,event_trigger_end_host_us,"
               << "orbbec_host_minus_trigger_start_us,orbbec_host_minus_trigger_end_us,"
               << "rgb_raw_ts_us,depth_raw_ts_us,"
               << "rgb_mapped_event_ts_us,depth_mapped_event_ts_us,"
               << "event_start_ts_us,event_end_ts_us,"
               << "delta_orbbec_to_event_us,event_minus_rgb_mapped_us,"
               << "depth_minus_rgb_raw_us,depth_minus_rgb_mapped_us\n";
        metadataHeaderWritten_ = true;
    }

    while (true) {
        auto it = pendingMetadata_.find(nextMetadataIdx_);
        if (it == pendingMetadata_.end()) break;
        imagesOfs << it->second.imageLines;
        csvOfs << it->second.csvRow;
        pendingMetadata_.erase(it);
        ++nextMetadataIdx_;
    }

    imagesOfs.close();
    csvOfs.close();
    if (!imagesOfs.good()) {
        Log::error("Recorder", "images.txt ordered append failed near idx="
                   + std::to_string(nextMetadataIdx_ == 0 ? 0 : nextMetadataIdx_ - 1) + ".");
    }
    if (!csvOfs.good()) {
        Log::error("Recorder", "sync_timestamps.csv ordered append failed near idx="
                   + std::to_string(nextMetadataIdx_ == 0 ? 0 : nextMetadataIdx_ - 1) + ".");
    }
}

DataRecorder::ImageWriteSample DataRecorder::writeImages(const WriteTask &task) {
    ImageWriteSample sample;
    const auto totalStart = std::chrono::steady_clock::now();
    std::ostringstream oss;
    oss << std::setfill('0') << std::setw(6) << task.idx;
    std::string idxStr = oss.str();

    // local flags/paths for files written in this task
    bool wroteRgb = false;
    bool wroteDepth = false;
    std::string writtenRgbPath;
    std::string writtenDepthPath;

    // ── 1. Write RGB JPEG ──────────────────────────────────────────────
    try {
        if (!task.orbbec.colorData.empty() &&
            task.orbbec.colorWidth > 0 && task.orbbec.colorHeight > 0) {
            sample.rgbInputBytes = task.orbbec.colorData.size();
            const std::string jpgPath =
                (frameDir_ / (idxStr + "_rgb.jpg")).string();
            cv::Mat rgb;
            bool encodeToJpeg = false;

            if (task.orbbec.colorFormat == OB_FORMAT_MJPG) {
                const size_t payloadSize = jpegPayloadSize(task.orbbec.colorData);
                // Check the cheap standalone-JPEG conditions for every frame.
                // The full decode/dimension validation is intentionally only
                // performed once per session so the hot path stays cheap.
                const bool standaloneMarkers = payloadSize > 0
                    && hasJpegMarker(task.orbbec.colorData.data(), payloadSize, 0xDB)
                    && hasJpegMarker(task.orbbec.colorData.data(), payloadSize, 0xC4);
                const bool directValidated = ensureMjpgDirectValidated(
                    task.orbbec, payloadSize, sample.rgbValidateUs);
                if (directValidated && standaloneMarkers) {
                    const auto writeStart = std::chrono::steady_clock::now();
                    std::ofstream ofs(jpgPath, std::ios::binary | std::ios::trunc);
                    if (ofs) {
                        ofs.write(reinterpret_cast<const char *>(task.orbbec.colorData.data()),
                                  static_cast<std::streamsize>(payloadSize));
                        ofs.close();
                    }
                    sample.rgbWriteUs += elapsedUs(
                        writeStart, std::chrono::steady_clock::now());
                    if (ofs.good()) {
                        wroteRgb = true;
                        writtenRgbPath = jpgPath;
                        sample.mjpgDirect = true;
                        sample.rgbFileBytes = payloadSize;
                    } else {
                        Log::error("Recorder", "Direct MJPG write failed for " + idxStr);
                    }
                } else {
                    sample.mjpgFallback = true;
                    if (directValidated && !standaloneMarkers) {
                        const uint64_t invalid = mjpgInvalidFrames_.fetch_add(1) + 1;
                        if (invalid == 1 || invalid % 100 == 0) {
                            Log::warn("Recorder", "MJPG frame is not a standalone JPEG for " + idxStr
                                      + "; using decode + encode fallback. Invalid="
                                      + std::to_string(invalid));
                        }
                    }
                    const size_t decodeSize = payloadSize > 0
                        ? payloadSize : task.orbbec.colorData.size();
                    const auto convertStart = std::chrono::steady_clock::now();
                    cv::Mat jpgBuf(1, static_cast<int>(decodeSize), CV_8UC1,
                                   const_cast<uint8_t *>(task.orbbec.colorData.data()));
                    rgb = cv::imdecode(jpgBuf, cv::IMREAD_COLOR);
                    sample.rgbConvertUs += elapsedUs(
                        convertStart, std::chrono::steady_clock::now());
                    encodeToJpeg = true;
                }
            } else if (task.orbbec.colorFormat == OB_FORMAT_BGR) {
                const size_t required = static_cast<size_t>(task.orbbec.colorWidth)
                                      * task.orbbec.colorHeight * 3;
                if (task.orbbec.colorData.size() >= required) {
                    rgb = cv::Mat(task.orbbec.colorHeight, task.orbbec.colorWidth,
                                  CV_8UC3,
                                  const_cast<uint8_t *>(task.orbbec.colorData.data()));
                    encodeToJpeg = true;
                }
            } else if (task.orbbec.colorFormat == OB_FORMAT_RGB) {
                const size_t required = static_cast<size_t>(task.orbbec.colorWidth)
                                      * task.orbbec.colorHeight * 3;
                if (task.orbbec.colorData.size() >= required) {
                    const auto convertStart = std::chrono::steady_clock::now();
                    cv::Mat source(task.orbbec.colorHeight, task.orbbec.colorWidth,
                                   CV_8UC3,
                                   const_cast<uint8_t *>(task.orbbec.colorData.data()));
                    cv::cvtColor(source, rgb, cv::COLOR_RGB2BGR);
                    sample.rgbConvertUs += elapsedUs(
                        convertStart, std::chrono::steady_clock::now());
                    encodeToJpeg = true;
                }
            } else if (task.orbbec.colorFormat == OB_FORMAT_YUYV ||
                       task.orbbec.colorFormat == OB_FORMAT_UYVY) {
                const size_t required = static_cast<size_t>(task.orbbec.colorWidth)
                                      * task.orbbec.colorHeight * 2;
                if (task.orbbec.colorData.size() >= required) {
                    const auto convertStart = std::chrono::steady_clock::now();
                    cv::Mat source(task.orbbec.colorHeight, task.orbbec.colorWidth,
                                   CV_8UC2,
                                   const_cast<uint8_t *>(task.orbbec.colorData.data()));
                    const int conversion = task.orbbec.colorFormat == OB_FORMAT_YUYV
                        ? cv::COLOR_YUV2BGR_YUY2 : cv::COLOR_YUV2BGR_UYVY;
                    cv::cvtColor(source, rgb, conversion);
                    sample.rgbConvertUs += elapsedUs(
                        convertStart, std::chrono::steady_clock::now());
                    encodeToJpeg = true;
                }
            } else if (task.orbbec.colorFormat == OB_FORMAT_NV12) {
                const size_t required = static_cast<size_t>(task.orbbec.colorWidth)
                                      * task.orbbec.colorHeight * 3 / 2;
                if (task.orbbec.colorData.size() >= required) {
                    const auto convertStart = std::chrono::steady_clock::now();
                    cv::Mat source(task.orbbec.colorHeight * 3 / 2,
                                   task.orbbec.colorWidth, CV_8UC1,
                                   const_cast<uint8_t *>(task.orbbec.colorData.data()));
                    cv::cvtColor(source, rgb, cv::COLOR_YUV2BGR_NV12);
                    sample.rgbConvertUs += elapsedUs(
                        convertStart, std::chrono::steady_clock::now());
                    encodeToJpeg = true;
                }
            } else {
                Log::error("Recorder", "Unsupported color format "
                           + std::to_string(static_cast<int>(task.orbbec.colorFormat))
                           + " for " + idxStr);
            }

            if (encodeToJpeg && !rgb.empty()) {
                const auto writeStart = std::chrono::steady_clock::now();
                const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 95};
                wroteRgb = cv::imwrite(jpgPath, rgb, params);
                sample.rgbWriteUs += elapsedUs(
                    writeStart, std::chrono::steady_clock::now());
                if (wroteRgb) {
                    writtenRgbPath = jpgPath;
                    sample.rgbFileBytes = std::filesystem::file_size(jpgPath);
                }
            }
            sample.rgbSuccess = wroteRgb;
        }
    }
    catch (const std::exception &e) {
        Log::error("Recorder", "RGB write error for " + idxStr + ": " + e.what());
    }

    // ── 2. Write Depth PNG (16-bit) ────────────────────────────────────
    try {
        if (!task.orbbec.depthData.empty() &&
            task.orbbec.depthWidth > 0 && task.orbbec.depthHeight > 0) {

            cv::Mat depth(task.orbbec.depthHeight, task.orbbec.depthWidth,
                          CV_16UC1, const_cast<uint16_t *>(task.orbbec.depthData.data()));

            std::string pngPath = (frameDir_ / (idxStr + "_depth.png")).string();
            // PNG compression level 1 is still bit-exact/lossless, while
            // substantially reducing the CPU spent searching for a smaller
            // deflate representation compared with OpenCV's default level 3.
            const std::vector<int> params = {cv::IMWRITE_PNG_COMPRESSION, 1};
            const auto writeStart = std::chrono::steady_clock::now();
            wroteDepth = cv::imwrite(pngPath, depth, params);
            sample.depthWriteUs = elapsedUs(
                writeStart, std::chrono::steady_clock::now());
            if (wroteDepth) {
                writtenDepthPath = pngPath;
                sample.depthFileBytes = std::filesystem::file_size(pngPath);
            }
            sample.depthSuccess = wroteDepth;
        }
    }
    catch (const std::exception &e) {
        Log::error("Recorder", "Depth write error for " + idxStr + ": " + e.what());
    }

    const auto metadataStart = std::chrono::steady_clock::now();
    try {
        MetadataRecord record;
        record.idx = task.idx;

        std::ostringstream imageLines;
        if (wroteRgb) {
            const uint64_t ts = task.orbbec.colorTimestampUs;
            imageLines << std::filesystem::path(writtenRgbPath).filename().string()
                       << " " << ts << " " << ts << "\n";
        }
        if (wroteDepth) {
            const uint64_t ts = task.orbbec.depthTimestampUs;
            imageLines << std::filesystem::path(writtenDepthPath).filename().string()
                       << " " << ts << " " << ts << "\n";
        }
        record.imageLines = imageLines.str();

        const std::string rgbFile = wroteRgb
            ? std::filesystem::path(writtenRgbPath).filename().string() : "";
        const std::string depthFile = wroteDepth
            ? std::filesystem::path(writtenDepthPath).filename().string() : "";
        const int64_t depthMinusRgbRaw =
            static_cast<int64_t>(task.orbbec.depthTimestampUs)
            - static_cast<int64_t>(task.orbbec.colorTimestampUs);
        const int64_t depthMinusRgbMapped =
            task.mappedDepthTimestampUs - task.mappedColorTimestampUs;
        const int64_t orbHostMinusTriggerStart =
            task.orbbec.hostArrivalTimestampUs - task.events.triggerStartHostReceiptUs;
        const int64_t orbHostMinusTriggerEnd =
            task.orbbec.hostArrivalTimestampUs - task.events.triggerEndHostReceiptUs;

        std::ostringstream csvRow;
        csvRow << task.idx << ","
               << task.seqNum << ","
               << rgbFile << ","
               << depthFile << ","
               << task.orbbec.colorFrameIndex << ","
               << task.orbbec.depthFrameIndex << ","
               << task.orbbec.rawColorFrameIndex << ","
               << task.orbbec.rawDepthFrameIndex << ","
               << task.orbbec.producedSeq << ","
               << task.events.sliceSeq << ","
               << task.events.triggerStartSeq << ","
               << task.events.triggerEndSeq << ","
               << task.eventCount << ","
               << task.appliedRgbFrameOffset << ","
               << task.orbbec.hostArrivalTimestampUs << ","
               << task.events.triggerStartHostReceiptUs << ","
               << task.events.triggerEndHostReceiptUs << ","
               << orbHostMinusTriggerStart << ","
               << orbHostMinusTriggerEnd << ","
               << task.orbbec.colorTimestampUs << ","
               << task.orbbec.depthTimestampUs << ","
               << task.mappedColorTimestampUs << ","
               << task.mappedDepthTimestampUs << ","
               << task.eventStartTs << ","
               << task.eventEndTs << ","
               << task.deltaOrbToEvsUs << ","
               << task.clockDiffUs << ","
               << depthMinusRgbRaw << ","
               << depthMinusRgbMapped << "\n";
        record.csvRow = csvRow.str();
        submitMetadata(std::move(record));
    }
    catch (const std::exception &e) {
        Log::error("Recorder", "Metadata commit error for " + idxStr + ": " + e.what());
    }

    sample.metadataWriteUs = elapsedUs(
        metadataStart, std::chrono::steady_clock::now());
    sample.totalUs = elapsedUs(totalStart, std::chrono::steady_clock::now());
    return sample;
}
