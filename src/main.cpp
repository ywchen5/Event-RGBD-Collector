// @code-review: for now, the system doesn't support multiple activation, so do not try this
// when the hardware trigger stopped, the system doesn't do re-initialization automatically.
// Thus just restart the system.

// And generally, the system doesn't fail, with many cases included.
// For example: start the trigger first, and just start the system. (misalign might happen because the first frame problem)
// Or, start the system first, then start the trigger. (misalign might happen because the jittering of trigger electric signal)
// On my test, both situation can be handled well. But there might still be some corner cases that we haven't tested, 
// if encountered, please let me know.

#include <iostream>
#include <thread>
#include <chrono>
#include <csignal>
#include <atomic>
#include <memory>
#include <string>
#include <cstring>
#include <exception>
#include <algorithm>
#include <cctype>
#include <vector>
#include <filesystem>
#include <cstddef>

#include <H5Cpp.h>

// OpenCV for visualisation
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

// Processing threads
#include "orbbec_processor.hpp"
#include "prophesee_processor.hpp"
#include "sync_processor.hpp"
#include "data_recorder.hpp"
#include "logger.hpp"

// ── Global stop flag for graceful shutdown ──────────────────────────────────
static std::atomic<bool> g_stop{false}; // @code-review: control the shutdown flow better rather than a global flag
static void signalHandler(int) { g_stop.store(true); }

// ── Command-line helpers ────────────────────────────────────────────────
// @code-review: cmd identifiers functions
static bool hasFlag(int argc, char *argv[], const char *flag) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return true;
    }
    return false;
}

static std::string getFlagValue(int argc, char *argv[], const char *flag,
                                const std::string &defaultVal = "") {
    for (int i = 1; i < argc - 1; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
    }
    return defaultVal;
}

static int64_t getInt64FlagValue(int argc, char *argv[], const char *flag,
                                 int64_t defaultVal = 0) {
    std::string value = getFlagValue(argc, argv, flag, "");
    if (value.empty()) return defaultVal;
    try {
        return std::stoll(value);
    }
    catch (const std::exception &) {
        Log::warn("Main", std::string("Invalid integer for ") + flag + ": " + value
                  + ". Using " + std::to_string(defaultVal) + ".");
        return defaultVal;
    }
}

static bool parseBoolValue(const std::string &value, bool defaultVal = false) {
    std::string lower = value;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "1" || lower == "true" || lower == "on" || lower == "yes") return true;
    if (lower == "0" || lower == "false" || lower == "off" || lower == "no") return false;
    return defaultVal;
}

static OBFormat parseColorFormat(const std::string &value, std::string &nameOut) {
    std::string upper = value;
    std::transform(upper.begin(), upper.end(), upper.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    nameOut = upper;
    if (upper == "MJPG" || upper == "MJPEG") return OB_FORMAT_MJPG;
    if (upper == "BGR") return OB_FORMAT_BGR;
    if (upper == "RGB") return OB_FORMAT_RGB;
    if (upper == "YUYV" || upper == "YUY2") return OB_FORMAT_YUYV;
    if (upper == "UYVY") return OB_FORMAT_UYVY;
    if (upper == "NV12") return OB_FORMAT_NV12;
    Log::warn("Main", "Unknown --color-format " + value + ". Using MJPG.");
    nameOut = "MJPG";
    return OB_FORMAT_MJPG;
}

// Get first positional argument (non-flag, non-flag-value)
// @code-review: also an identifier function
static std::string getPositional(int argc, char *argv[]) {
    for (int i = 1; i < argc; ++i) {
        // Skip known flags and their values
        if (std::strcmp(argv[i], "--store") == 0) continue;
        if (std::strcmp(argv[i], "--no-display") == 0) continue;
        if (std::strcmp(argv[i], "--two-trigger-diagnostic") == 0) continue;
        if (std::strcmp(argv[i], "--single-trigger-diagnostic") == 0) continue;
        if (std::strcmp(argv[i], "--output") == 0 ||
            std::strcmp(argv[i], "-o") == 0 ||
            std::strcmp(argv[i], "--max-synced-pairs") == 0 ||
            std::strcmp(argv[i], "--rgb-event-offset-us") == 0 ||
            std::strcmp(argv[i], "--rgb-event-offset-frames") == 0 ||
            std::strcmp(argv[i], "--color-format") == 0 ||
            std::strcmp(argv[i], "--color-auto-exposure") == 0 ||
            std::strcmp(argv[i], "--color-exposure") == 0 ||
            std::strcmp(argv[i], "--color-gain") == 0 ||
            std::strcmp(argv[i], "--color-auto-white-balance") == 0 ||
            std::strcmp(argv[i], "--color-white-balance") == 0 ||
            std::strcmp(argv[i], "--color-auto-exposure-priority") == 0 ||
            std::strcmp(argv[i], "--color-power-line-frequency") == 0) {
            ++i;  // skip the value after --output/-o
            continue;
        }
        // Not a flag → treat as positional (raw file path)
        return argv[i];
    }
    return "";
}

// ── Visualisation helpers ───────────────────────────────────────────────

/// Decode Orbbec color data (MJPG compressed) into a BGR cv::Mat.
static cv::Mat decodeColor(const OrbbecFrameData &ob) {
    if (ob.colorData.empty() || ob.colorWidth == 0) return {};
    size_t rawBgrSize = static_cast<size_t>(ob.colorWidth) * ob.colorHeight * 3;
    if (ob.colorFormat == OB_FORMAT_MJPG ||
        (ob.colorFormat == OB_FORMAT_UNKNOWN && ob.colorData.size() < rawBgrSize)) {
        // MJPG compressed → decode
        // @code-review: for now we use opencv for visualization, maybe the decoding can not be optimized here
        // @code-review: this will be called for every frame, a waste.
        cv::Mat buf(1, static_cast<int>(ob.colorData.size()), CV_8UC1,
                    const_cast<uint8_t *>(ob.colorData.data()));
        return cv::imdecode(buf, cv::IMREAD_COLOR);
    }
    if (ob.colorFormat == OB_FORMAT_RGB) {
        cv::Mat rgb(ob.colorHeight, ob.colorWidth, CV_8UC3,
                    const_cast<uint8_t *>(ob.colorData.data()));
        cv::Mat bgr;
        cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
        return bgr;
    }
    if (ob.colorFormat == OB_FORMAT_YUYV || ob.colorFormat == OB_FORMAT_YUY2) {
        cv::Mat yuyv(ob.colorHeight, ob.colorWidth, CV_8UC2,
                     const_cast<uint8_t *>(ob.colorData.data()));
        cv::Mat bgr;
        cv::cvtColor(yuyv, bgr, cv::COLOR_YUV2BGR_YUY2);
        return bgr;
    }
    if (ob.colorFormat == OB_FORMAT_UYVY) {
        cv::Mat uyvy(ob.colorHeight, ob.colorWidth, CV_8UC2,
                     const_cast<uint8_t *>(ob.colorData.data()));
        cv::Mat bgr;
        cv::cvtColor(uyvy, bgr, cv::COLOR_YUV2BGR_UYVY);
        return bgr;
    }
    if (ob.colorFormat == OB_FORMAT_NV12) {
        cv::Mat nv12(ob.colorHeight + ob.colorHeight / 2, ob.colorWidth, CV_8UC1,
                     const_cast<uint8_t *>(ob.colorData.data()));
        cv::Mat bgr;
        cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);
        return bgr;
    }
    return cv::Mat(ob.colorHeight, ob.colorWidth, CV_8UC3,
                   const_cast<uint8_t *>(ob.colorData.data())).clone();
}

/// Convert Orbbec depth (uint16) to a JET-coloured BGR cv::Mat.
// @code-review: also an overhead just for visualization, maybe can be optimized, but the GPU transfer is also an overhead.
// @code-review: so leave it here.
static cv::Mat coloriseDepth(const OrbbecFrameData &ob) {
    if (ob.depthData.empty() || ob.depthWidth == 0) return {};
    cv::Mat raw(ob.depthHeight, ob.depthWidth, CV_16UC1,
                const_cast<uint16_t *>(ob.depthData.data()));
    // Normalise to 0-255 (clamp max ~5000 mm → 5 m viewing range)
    cv::Mat norm;
    double maxDepth = 5000.0;
    raw.convertTo(norm, CV_8UC1, 255.0 / maxDepth);
    cv::Mat coloured;
    cv::applyColorMap(norm, coloured, cv::COLORMAP_JET);
    // Make invalid (depth==0) pixels black
    for (int r = 0; r < raw.rows; ++r) {
        const uint16_t *dptr = raw.ptr<uint16_t>(r);
        cv::Vec3b *cptr = coloured.ptr<cv::Vec3b>(r);
        for (int c = 0; c < raw.cols; ++c) {
            if (dptr[c] == 0) cptr[c] = cv::Vec3b(0, 0, 0);
        }
    }
    return coloured;
}

/// Convert CdFrameData into a displayable cv::Mat.
// @code-review: generalizable code interface.
static cv::Mat cdFrameToMat(const CdFrameData &cd) {
    if (!cd.valid || cd.frameData.empty() || cd.width == 0) return {};
    // MetavisionSDK PeriodicFrameGeneration produces BGR 3-channel
    int channels = static_cast<int>(cd.frameData.size()) / (cd.width * cd.height);
    if (channels == 3) {
        return cv::Mat(cd.height, cd.width, CV_8UC3,
                       const_cast<uint8_t *>(cd.frameData.data())).clone();
    } else if (channels == 1) {
        return cv::Mat(cd.height, cd.width, CV_8UC1,
                       const_cast<uint8_t *>(cd.frameData.data())).clone();
    }
    return {};
}

static cv::Mat eventSliceToMat(const EventSliceData &slice, int width, int height) {
    if (width <= 0 || height <= 0) return {};

    cv::Mat image(height, width, CV_8UC3, cv::Scalar(128, 128, 128));
    for (const auto &event : slice.events) {
        if (event.x >= width || event.y >= height) continue;
        image.at<cv::Vec3b>(event.y, event.x) =
            event.p > 0 ? cv::Vec3b(0, 0, 255) : cv::Vec3b(255, 0, 0);
    }
    return image;
}

static void writeProjectionEventH5(const std::filesystem::path &path,
                                   const EventSliceData &slice) {
    H5::CompType fileType(sizeof(uint16_t) * 2 + sizeof(int16_t) + sizeof(int64_t));
    size_t offset = 0;
    fileType.insertMember("x", offset, H5::PredType::NATIVE_UINT16);
    offset += sizeof(uint16_t);
    fileType.insertMember("y", offset, H5::PredType::NATIVE_UINT16);
    offset += sizeof(uint16_t);
    fileType.insertMember("p", offset, H5::PredType::NATIVE_INT16);
    offset += sizeof(int16_t);
    fileType.insertMember("t", offset, H5::PredType::NATIVE_INT64);

    H5::CompType memoryType(sizeof(CdEvent));
    memoryType.insertMember("x", offsetof(CdEvent, x), H5::PredType::NATIVE_UINT16);
    memoryType.insertMember("y", offsetof(CdEvent, y), H5::PredType::NATIVE_UINT16);
    memoryType.insertMember("p", offsetof(CdEvent, p), H5::PredType::NATIVE_INT16);
    memoryType.insertMember("t", offsetof(CdEvent, t), H5::PredType::NATIVE_INT64);

    const hsize_t dims[1] = {static_cast<hsize_t>(slice.events.size())};
    H5::DataSpace dataSpace(1, dims);
    H5::H5File file(path.string(), H5F_ACC_TRUNC);
    H5::DataSet dataSet = file.createDataSet("events", fileType, dataSpace);
    if (!slice.events.empty()) {
        dataSet.write(slice.events.data(), memoryType);
    }

    H5::DataSpace attrSpace(H5S_SCALAR);
    const auto attrType = H5::PredType::NATIVE_INT64;
    const int64_t startTs = slice.startTs;
    const int64_t endTs = slice.endTs;
    file.createAttribute("start_ts", attrType, attrSpace).write(attrType, &startTs);
    file.createAttribute("end_ts", attrType, attrSpace).write(attrType, &endTs);
}

/// Render a terminal-style log panel (black background, coloured text).
/// Uses very small monospace font to maximise the number of visible lines.
// @code-review: this is a simple implementation for demonstration, can be optimized and enhanced (e.g. support markdown-like formatting, or even HTML).
static cv::Mat renderLogPanel(int width, int height) {
    cv::Mat panel(height, width, CV_8UC3, cv::Scalar(15, 15, 15)); // near-black bg

    // Title bar
    cv::rectangle(panel, cv::Rect(0, 0, width, 22), cv::Scalar(40, 40, 40), cv::FILLED);
    cv::putText(panel, "LOG TERMINAL", cv::Point(8, 15),
                cv::FONT_HERSHEY_PLAIN, 0.95, cv::Scalar(0, 220, 180), 1, cv::LINE_AA);

    auto logs = Log::getLogSnapshot();

    // Font config: FONT_HERSHEY_PLAIN at scale 0.75 gives a compact monospace look
    const double fontScale = 0.75;
    const int    fontFace  = cv::FONT_HERSHEY_PLAIN;
    const int    lineH     = 13;    // pixels per line
    const int    startY    = 32;    // first line Y position
    const int    leftPad   = 4;
    const int    maxLines  = (height - startY - 2) / lineH;
    const int    maxChars  = (width - leftPad - 4) / 6;  // ~6px per char at this scale

    // Flatten log entries: long lines get word-wrapped
    struct DisplayLine {
        std::string text;
        int level;
    };
    std::vector<DisplayLine> displayLines;
    displayLines.reserve(logs.size() * 2);

    for (auto &entry : logs) {
        const std::string &t = entry.text;
        if (static_cast<int>(t.size()) <= maxChars) {
            displayLines.push_back({t, entry.level});
        } else {
            // Wrap long lines
            for (size_t pos = 0; pos < t.size(); pos += maxChars) {
                std::string chunk = t.substr(pos, maxChars);
                displayLines.push_back({(pos > 0 ? "  " : "") + chunk, entry.level});
            }
        }
    }

    // Show the most recent lines that fit
    int startIdx = 0;
    if (static_cast<int>(displayLines.size()) > maxLines)
        startIdx = static_cast<int>(displayLines.size()) - maxLines;

    for (int i = startIdx; i < static_cast<int>(displayLines.size()); ++i) {
        int y = startY + (i - startIdx) * lineH;
        // Colour by severity
        cv::Scalar col;
        switch (displayLines[i].level) {
            case 1:  col = cv::Scalar(0, 190, 255); break; // warn: orange
            case 2:  col = cv::Scalar(80, 80, 255);  break; // error: red
            default: col = cv::Scalar(180, 190, 180); break; // info: light green-grey
        }
        // Highlight section headers (lines starting with "---" title "---")
        if (displayLines[i].text.find("--- ") == 0) {
            col = cv::Scalar(255, 200, 100); // cyan-blue for headers
        }
        // Highlight separator lines (pure dashes inside body)
        else if (displayLines[i].text.find("------") != std::string::npos) {
            col = cv::Scalar(100, 100, 100); // dim grey
        }
        cv::putText(panel, displayLines[i].text, cv::Point(leftPad, y),
                    fontFace, fontScale, col, 1, cv::LINE_AA);
    }

    // Scrollbar indicator on right edge
    if (static_cast<int>(displayLines.size()) > maxLines) {
        int totalLines = static_cast<int>(displayLines.size());
        float viewFrac = static_cast<float>(maxLines) / totalLines;
        float posFrac  = static_cast<float>(startIdx) / totalLines;
        int barH = std::max(10, static_cast<int>(viewFrac * (height - startY)));
        int barY = startY + static_cast<int>(posFrac * (height - startY));
        cv::rectangle(panel, cv::Rect(width - 4, barY, 3, barH),
                      cv::Scalar(80, 80, 80), cv::FILLED);
    }

    return panel;
}

// main loop
int main(int argc, char *argv[]) {
    std::signal(SIGINT, signalHandler);

    // ── Parse arguments ─────────────────────────────────────────────────
    bool storeEnabled   = hasFlag(argc, argv, "--store");
    bool displayEnabled = !hasFlag(argc, argv, "--no-display");
    bool twoTriggerDiagnostic =
        hasFlag(argc, argv, "--two-trigger-diagnostic") ||
        hasFlag(argc, argv, "--single-trigger-diagnostic");
    std::string outputRoot = getFlagValue(argc, argv, "--output",
                             getFlagValue(argc, argv, "-o", "./output"));
    int64_t maxSyncedPairs = getInt64FlagValue(argc, argv, "--max-synced-pairs", 0);
    int64_t rgbEventOffsetUs = getInt64FlagValue(argc, argv, "--rgb-event-offset-us", 0);
    int64_t rgbEventOffsetFrames = getInt64FlagValue(argc, argv, "--rgb-event-offset-frames", 0);
    if (rgbEventOffsetFrames != 0) {
        rgbEventOffsetUs += rgbEventOffsetFrames * 33333;
    }
    OrbbecColorControlConfig colorControl;
    std::string colorFormatName;
    colorControl.colorFormat = parseColorFormat(
        getFlagValue(argc, argv, "--color-format", "MJPG"), colorFormatName);
    colorControl.colorFormatName = colorFormatName;
    if (hasFlag(argc, argv, "--color-auto-exposure")) {
        colorControl.autoExposure = parseBoolValue(
            getFlagValue(argc, argv, "--color-auto-exposure", "true"), true);
    }
    if (hasFlag(argc, argv, "--color-exposure")) {
        colorControl.exposure = static_cast<int32_t>(
            getInt64FlagValue(argc, argv, "--color-exposure", 0));
    }
    if (hasFlag(argc, argv, "--color-gain")) {
        colorControl.gain = static_cast<int32_t>(
            getInt64FlagValue(argc, argv, "--color-gain", 0));
    }
    if (hasFlag(argc, argv, "--color-auto-white-balance")) {
        colorControl.autoWhiteBalance = parseBoolValue(
            getFlagValue(argc, argv, "--color-auto-white-balance", "true"), true);
    }
    if (hasFlag(argc, argv, "--color-white-balance")) {
        colorControl.whiteBalance = static_cast<int32_t>(
            getInt64FlagValue(argc, argv, "--color-white-balance", 0));
    }
    if (hasFlag(argc, argv, "--color-auto-exposure-priority")) {
        colorControl.autoExposurePriority = static_cast<int32_t>(
            getInt64FlagValue(argc, argv, "--color-auto-exposure-priority", 0));
    }
    if (hasFlag(argc, argv, "--color-power-line-frequency")) {
        colorControl.powerLineFrequency = static_cast<int32_t>(
            getInt64FlagValue(argc, argv, "--color-power-line-frequency", 0));
    }
    std::string rawFile = getPositional(argc, argv);

    if (storeEnabled) {
        Log::info("Main", "Recording enabled.  Output root: " + outputRoot);
    }
    if (displayEnabled) {
        Log::info("Main", "Visualisation enabled.  Press 'q' or ESC to quit.");
    }
    if (maxSyncedPairs > 0) {
        Log::info("Main", "Diagnostic capture limit: "
                  + std::to_string(maxSyncedPairs) + " synced pairs.");
    }
    if (rgbEventOffsetUs != 0) {
        Log::info("Main", "RGB-event visual offset enabled: "
                  + std::to_string(rgbEventOffsetUs) + " us.");
    }
    Log::info("Main", "Orbbec color format: " + colorControl.colorFormatName);
    if (twoTriggerDiagnostic) {
        Log::info("Main", "Two-trigger diagnostic enabled. Sync, recording, and visualisation are disabled.");
        if (hasFlag(argc, argv, "--single-trigger-diagnostic")) {
            Log::warn("Main", "--single-trigger-diagnostic is deprecated; running two-trigger diagnostic so one event slice can be produced.");
        }
        storeEnabled = false;
        displayEnabled = false;
    }

    // ════════════════════════════════════════════════════════════════════
    //  1.  Orbbec camera  –  runs in its own thread
    // ════════════════════════════════════════════════════════════════════
    std::unique_ptr<OrbbecProcessor> orbbec;
    try {
        orbbec = std::make_unique<OrbbecProcessor>(colorControl, twoTriggerDiagnostic);
        orbbec->start();  // launches the processing thread
    }
    catch (const std::exception &e) {
        Log::error("Main", std::string("Orbbec camera initialization failed: ") + e.what());
        Log::error("Main", "Check device connection/power, firmware, and metadata registration on Windows.");
        return 2;
    }
    catch (...) {
        Log::error("Main", "Orbbec camera initialization failed with unknown error.");
        return 2;
    }

    // ════════════════════════════════════════════════════════════════════
    //  2.  Prophesee (event) camera – runs in its own thread
    // ════════════════════════════════════════════════════════════════════
    std::unique_ptr<PropheseeProcessor> prophesee;
    bool hasEventCam = false;

    try {
        if (!rawFile.empty()) {
            prophesee = std::make_unique<PropheseeProcessor>(33000, rawFile, twoTriggerDiagnostic);
        } else {
            prophesee = std::make_unique<PropheseeProcessor>(33000, "", twoTriggerDiagnostic);
        }
        prophesee->start();  // launches the processing thread
        hasEventCam = true;
    }
    catch (const std::exception &e) {
        Log::error("Main", std::string("Prophesee camera not available: ") + e.what());
        Log::info("Main", "Running Orbbec-only mode. Press Ctrl+C to quit.");
    }

    if (twoTriggerDiagnostic) {
        if (!hasEventCam) {
            Log::error("Main", "Two-trigger diagnostic requires both cameras.");
            orbbec->stop();
            return 3;
        }

        Log::info("Main", "Waiting for two Prophesee rising-edge triggers, two Orbbec framesets, and one event slice...");
        std::vector<OrbbecFrameData> orbFrames;
        EventSliceData eventSlice;
        while (!g_stop.load()) {
            OrbbecFrameData orbFrame;
            while (orbFrames.size() < 2 && orbbec->popFrame(orbFrame)) {
                if (orbFrame.valid) {
                    orbFrames.push_back(std::move(orbFrame));
                }
            }
            if (!eventSlice.valid) {
                prophesee->popSlice(eventSlice);
            }

            if (orbFrames.size() == 2 && eventSlice.valid) {
                Log::LogBlock blk("Two Trigger Diagnostic");
                blk.kv("Event trigger seq", std::to_string(eventSlice.triggerStartSeq)
                       + "->" + std::to_string(eventSlice.triggerEndSeq));
                blk.kv("Event trigger device ts", std::to_string(eventSlice.startTs)
                       + "->" + std::to_string(eventSlice.endTs) + " us");
                blk.kv("Event trigger host receipt",
                       std::to_string(eventSlice.triggerStartHostReceiptUs)
                       + "->" + std::to_string(eventSlice.triggerEndHostReceiptUs) + " us");
                blk.kv("Event count", eventSlice.events.size());
                for (size_t i = 0; i < orbFrames.size(); ++i) {
                    const auto &frame = orbFrames[i];
                    const std::string prefix = "Orbbec frame " + std::to_string(i);
                    blk.kv(prefix + " indices", "color=" + std::to_string(frame.colorFrameIndex)
                           + " depth=" + std::to_string(frame.depthFrameIndex)
                           + " raw_color=" + std::to_string(frame.rawColorFrameIndex)
                           + " raw_depth=" + std::to_string(frame.rawDepthFrameIndex));
                    blk.kv(prefix + " device ts", "color=" + std::to_string(frame.colorTimestampUs)
                           + " depth=" + std::to_string(frame.depthTimestampUs) + " us");
                    blk.kv(prefix + " host arrival",
                           std::to_string(frame.hostArrivalTimestampUs) + " us");
                    blk.kv(prefix + " - trigger start host",
                           std::to_string(frame.hostArrivalTimestampUs
                                          - eventSlice.triggerStartHostReceiptUs) + " us");
                    blk.kv(prefix + " - trigger end host",
                           std::to_string(frame.hostArrivalTimestampUs
                                          - eventSlice.triggerEndHostReceiptUs) + " us");
                }
                Log::banner(blk.title(), blk.body());

                try {
                    const std::filesystem::path diagnosticDir =
                        std::filesystem::path(outputRoot) / "two_trigger_diagnostic";
                    std::filesystem::create_directories(diagnosticDir);
                    const std::filesystem::path projectionSessionDir =
                        diagnosticDir / "projection_session";
                    const std::filesystem::path projectionFrameDir =
                        projectionSessionDir / "frame";
                    const std::filesystem::path projectionEventDir =
                        projectionSessionDir / "event";
                    std::filesystem::create_directories(projectionFrameDir);
                    std::filesystem::create_directories(projectionEventDir);

                    const cv::Mat eventImage = eventSliceToMat(
                        eventSlice, prophesee->sensorWidth(), prophesee->sensorHeight());
                    if (!eventImage.empty()) {
                        cv::imwrite((diagnosticDir / "event_slice_0_1.png").string(), eventImage);
                    }

                    for (size_t i = 0; i < orbFrames.size(); ++i) {
                        const auto &frame = orbFrames[i];
                        const std::string index = std::to_string(i);
                        const std::string prefix = i == 0 ? "000000" : "000001";

                        const cv::Mat rgb = decodeColor(frame);
                        if (!rgb.empty()) {
                            cv::imwrite((diagnosticDir / ("rgb_" + index + ".jpg")).string(), rgb);
                            cv::imwrite((projectionFrameDir / (prefix + "_rgb.jpg")).string(), rgb);
                        }

                        if (!frame.depthData.empty()) {
                            const cv::Mat depthRaw(
                                frame.depthHeight, frame.depthWidth, CV_16UC1,
                                const_cast<uint16_t *>(frame.depthData.data()));
                            cv::imwrite((diagnosticDir / ("depth_raw_" + index + ".png")).string(),
                                        depthRaw);
                            cv::imwrite((projectionFrameDir / (prefix + "_depth.png")).string(),
                                        depthRaw);
                        }

                        const cv::Mat depthColor = coloriseDepth(frame);
                        if (!depthColor.empty()) {
                            cv::imwrite((diagnosticDir / ("depth_color_" + index + ".png")).string(),
                                        depthColor);
                        }

                        writeProjectionEventH5(
                            projectionEventDir / (prefix + ".h5"), eventSlice);
                    }

                    Log::info("Main", "Two-trigger diagnostic images saved to: "
                              + diagnosticDir.string());
                    Log::info("Main", "Parallel-Projection-test session saved to: "
                              + projectionSessionDir.string());
                    Log::info("Main", "Run projection with: ImagePairProcessor.exe \""
                              + projectionSessionDir.string()
                              + "\" D:\\ywchen\\Parallel-Projection-test\\data\\stereo_config.json \""
                              + (diagnosticDir / "projection_output").string() + "\"");
                }
                catch (const std::exception &e) {
                    Log::error("Main", std::string("Failed to save diagnostic images: ") + e.what());
                }
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        prophesee->stop();
        orbbec->stop();
        return g_stop.load() ? 1 : 0;
    }

    // ════════════════════════════════════════════════════════════════════
    //  3.  Sync processor – pairs Orbbec frames with event slices
    // ════════════════════════════════════════════════════════════════════
    std::unique_ptr<SyncProcessor> sync;
    if (hasEventCam) {
        sync = std::make_unique<SyncProcessor>(*orbbec, *prophesee, rgbEventOffsetUs);
        sync->start();
    }

    // ════════════════════════════════════════════════════════════════════
    //  3.5  Data recorder (--store)
    // ════════════════════════════════════════════════════════════════════
    std::unique_ptr<DataRecorder> recorder;
    if (storeEnabled && hasEventCam) {
        recorder = std::make_unique<DataRecorder>(outputRoot);
        recorder->start();
    }

    // ════════════════════════════════════════════════════════════════════
    //  4.  Main loop – consume synchronised pairs + visualisation
    // ════════════════════════════════════════════════════════════════════
    SyncedPair pair;
    uint64_t pairCount    = 0;
    uint64_t obOnlyCount  = 0;

    // Display target size – each panel size in the 2x2 grid
    const int PANEL_W = 640;
    const int PANEL_H = 360;
    const int CANVAS_W = PANEL_W * 2;  // total width  = 1280
    const int CANVAS_H = PANEL_H * 2;  // total height = 720

    // Create single combined window
    if (displayEnabled) {
        cv::namedWindow("Sensor Dashboard", cv::WINDOW_NORMAL);
        cv::resizeWindow("Sensor Dashboard", CANVAS_W, CANVAS_H);
    }

    // Persistent panel images (keep last valid frame when no new data)
    cv::Mat panelEvent(PANEL_H, PANEL_W, CV_8UC3, cv::Scalar(30, 30, 30));
    cv::Mat panelRGB  (PANEL_H, PANEL_W, CV_8UC3, cv::Scalar(30, 30, 30));
    cv::Mat panelDepth(PANEL_H, PANEL_W, CV_8UC3, cv::Scalar(30, 30, 30));

    // Draw placeholder text on initial panels
    cv::putText(panelEvent, "Event Camera - Waiting...", cv::Point(150, 180),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(100, 100, 100), 1);
    cv::putText(panelRGB,   "RGB Camera - Waiting...",   cv::Point(170, 180),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(100, 100, 100), 1);
    cv::putText(panelDepth, "Depth Camera - Waiting...", cv::Point(150, 180),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(100, 100, 100), 1);

    while (!g_stop.load()) {
        // If the event camera was opened and has stopped, exit the loop
        if (hasEventCam && !prophesee->isRunning()) break;

        bool gotFrame = false;   // track whether we got new data this iteration

        if (hasEventCam && sync) {
            // ── Synced mode: consume matched pairs ──────────────────────
            SyncedPair displayPair;
            bool hasDisplayPair = false;

            while (sync->popPair(pair)) {
                if (!pair.valid) {
                    continue;
                }
                gotFrame = true;
                pairCount++;

                // Record to disk if --store is active
                if (recorder) {
                    recorder->enqueue(pair);
                }

                // ── Update panel images ─────────────────────────────────
                if (displayEnabled) {
                    displayPair = pair;
                    hasDisplayPair = true;
                }

                if (maxSyncedPairs > 0 &&
                    pairCount >= static_cast<uint64_t>(maxSyncedPairs)) {
                    Log::info("Main", "Reached diagnostic capture limit: "
                              + std::to_string(pairCount) + " synced pairs.");
                    g_stop.store(true);
                    break;
                }
            }

            if (displayEnabled && hasDisplayPair) {
                cv::Mat evFrame = cdFrameToMat(displayPair.cdFrame);
                if (!evFrame.empty()) {
                    cv::resize(evFrame, panelEvent, cv::Size(PANEL_W, PANEL_H));
                }

                cv::Mat rgb = decodeColor(displayPair.orbbec);
                if (!rgb.empty()) {
                    cv::resize(rgb, panelRGB, cv::Size(PANEL_W, PANEL_H));
                }

                cv::Mat depthJet = coloriseDepth(displayPair.orbbec);
                if (!depthJet.empty()) {
                    cv::resize(depthJet, panelDepth, cv::Size(PANEL_W, PANEL_H));
                }
            }
        } else {
            // ── Orbbec-only mode ────────────────────────────────────────
            OrbbecFrameData obFrame;
            if (orbbec->getLatestFrame(obFrame) && obFrame.valid) {
                gotFrame = true;
                obOnlyCount++;

                if (displayEnabled) {
                    cv::Mat rgb = decodeColor(obFrame);
                    if (!rgb.empty()) {
                        cv::resize(rgb, panelRGB, cv::Size(PANEL_W, PANEL_H));
                    }

                    cv::Mat depthJet = coloriseDepth(obFrame);
                    if (!depthJet.empty()) {
                        cv::resize(depthJet, panelDepth, cv::Size(PANEL_W, PANEL_H));
                    }
                }
            }
        }

        // ── Compose the 2×2 dashboard and show ─────────────────────────
        if (displayEnabled) {
            // Render the log terminal panel (top-right)
            cv::Mat panelLog = renderLogPanel(PANEL_W, PANEL_H);

            // Add panel labels
            auto addLabel = [](cv::Mat &img, const std::string &label) {
                cv::rectangle(img, cv::Rect(0, 0, static_cast<int>(label.size()) * 13 + 16, 26),
                              cv::Scalar(0, 0, 0), cv::FILLED);
                cv::putText(img, label, cv::Point(8, 18),
                            cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            };
            addLabel(panelEvent, "Event Accumulation");
            addLabel(panelRGB,   "RGB Image");
            addLabel(panelDepth, "Aligned Depth (JET)");

            // Assemble 2×2 canvas:
            //   top-left  = Event  |  top-right    = Log
            //   bot-left  = RGB    |  bot-right    = Depth
            cv::Mat canvas(CANVAS_H, CANVAS_W, CV_8UC3);
            panelEvent.copyTo(canvas(cv::Rect(0,       0,       PANEL_W, PANEL_H)));
            panelLog  .copyTo(canvas(cv::Rect(PANEL_W, 0,       PANEL_W, PANEL_H)));
            panelRGB  .copyTo(canvas(cv::Rect(0,       PANEL_H, PANEL_W, PANEL_H)));
            panelDepth.copyTo(canvas(cv::Rect(PANEL_W, PANEL_H, PANEL_W, PANEL_H)));

            // Draw grid lines
            cv::line(canvas, cv::Point(PANEL_W, 0), cv::Point(PANEL_W, CANVAS_H),
                     cv::Scalar(100, 100, 100), 2);
            cv::line(canvas, cv::Point(0, PANEL_H), cv::Point(CANVAS_W, PANEL_H),
                     cv::Scalar(100, 100, 100), 2);

            cv::imshow("Sensor Dashboard", canvas);

            int key = cv::waitKey(1);
            if (key == 'q' || key == 'Q' || key == 27 /*ESC*/) {
                Log::info("Main", "Quit key pressed.");
                g_stop.store(true);
                break;
            }
        } else if (!gotFrame) {
            // No display, no new data → sleep to avoid busy-spinning
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // Destroy windows
    if (displayEnabled) {
        cv::destroyAllWindows();
    }

    // ════════════════════════════════════════════════════════════════════
    //  5.  Cleanup
    // ════════════════════════════════════════════════════════════════════
    if (recorder) recorder->stop();
    if (sync) sync->stop();
    if (hasEventCam) prophesee->stop();
    if (orbbec) orbbec->stop();

    Log::info("Main", "Finished. Synced pairs: " + std::to_string(pairCount)
             + "  Orbbec-only frames: " + std::to_string(obOnlyCount));
    return 0;
}
