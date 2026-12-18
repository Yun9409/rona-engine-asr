package com.korastudio.app;

import android.content.Context;
import android.media.AudioFormat;
import android.media.MediaCodec;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import com.k2fsa.sherpa.onnx.FeatureConfig;
import com.k2fsa.sherpa.onnx.OfflineModelConfig;
import com.k2fsa.sherpa.onnx.OfflineRecognizer;
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig;
import com.k2fsa.sherpa.onnx.OfflineRecognizerResult;
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig;
import com.k2fsa.sherpa.onnx.OfflineStream;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.json.JSONArray;
import org.json.JSONObject;

/**
 * Optional real-time Korean subtitle pipeline for RONA Media Player:
 * - Strict zero-overhead when OFF; activates ONLY when Korean subtitles are turned ON.
 * - Loads & incrementally caches `<mediaBase>.ko.srt` in the same folder.
 * - Extracts +10~15s look-ahead 16kHz mono float PCM via Android `MediaExtractor` + `MediaCodec`
 *   (with graceful fallback on legacy AVI/WMV codecs unsupported by Android hardware/software codecs).
 * - Runs on-device ASR with `sherpa-onnx` + `SenseVoice-small` (`model.int8.onnx` + `tokens.txt`).
 * - Safely snapshots `/slots/0` KV cache of main LLM and Auto-Swaps `TranslateGemma 4B` (`n_ctx` 512~1024,
 *   zero RP prompt / zero RAG, previous 1~2 lines + current sentence only), auto-unloading on exit.
 * - Supports swappable translation engines: `translategemma`, `uncensored_gguf`, `remote_api`, `aicore`.
 */
public final class KoraMediaSubtitleEngine {
    public interface Listener {
        void onStatusChanged(String statusText, boolean busy, boolean error);
        void onCueUpdated();
    }

    public interface DownloadProgressCallback {
        void onProgress(String phase, int percent, double downloadedMb, double totalMb);
    }

    public static final class SrtCue {
        public final long startMs;
        public final long endMs;
        public final String text;

        public SrtCue(long startMs, long endMs, String text) {
            this.startMs = startMs;
            this.endMs = endMs;
            this.text = text;
        }
    }

    private static final class SpeechSegment {
        final long startMs;
        final long endMs;
        final float[] samples16k;

        SpeechSegment(long startMs, long endMs, float[] samples16k) {
            this.startMs = startMs;
            this.endMs = endMs;
            this.samples16k = samples16k;
        }
    }

    private static final String SENSEVOICE_DIR_NAME = "sensevoice-small";
    private static final String[] SENSEVOICE_MODEL_URLS = new String[] {
        "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/resolve/main/model.int8.onnx",
        "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx"
    };
    private static final String[] SENSEVOICE_TOKENS_URLS = new String[] {
        "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/resolve/main/tokens.txt",
        "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt"
    };

    private static final Pattern SRT_TIME_LINE = Pattern.compile(
        "(\\d{1,2}):(\\d{2}):(\\d{2})[,.](\\d{3})\\s*-->\\s*(\\d{1,2}):(\\d{2}):(\\d{2})[,.](\\d{3})"
    );
    private static final Pattern SENSEVOICE_TAG_PATTERN = Pattern.compile("<\\|[^|]+\\|>");

    private static final AtomicBoolean sAsrDownloading = new AtomicBoolean(false);
    private static final Object RECOGNIZER_LOCK = new Object();
    private static volatile OfflineRecognizer sSharedRecognizer = null;
    private static volatile String sLoadedRecognizerSignature = "";

    private final Context appContext;
    private volatile Listener listener;
    private final CopyOnWriteArrayList<SrtCue> cues = new CopyOnWriteArrayList<>();
    private final BitSet processedSeconds = new BitSet();
    private final AtomicLong currentPositionMs = new AtomicLong(0L);
    private final AtomicLong mediaDurationMs = new AtomicLong(0L);
    private final AtomicInteger seekGeneration = new AtomicInteger(0);
    private volatile File activeMediaFile = null;
    private volatile File activeKoSrtFile = null;
    private volatile boolean enabled = false;
    private volatile boolean running = false;
    private volatile boolean extractorUnsupportedForFile = false;
    private volatile Thread workerThread = null;
    private volatile boolean swapHeldByThisEngine = false;

    public KoraMediaSubtitleEngine(Context ctx, Listener listener) {
        this.appContext = ctx.getApplicationContext() != null ? ctx.getApplicationContext() : ctx;
        this.listener = listener;
    }

    public void setListener(Listener listener) {
        this.listener = listener;
    }

    public boolean isEnabled() {
        return enabled;
    }

    public synchronized void bindMediaFile(File mediaFile, long durationMs) {
        stopWorkerOnly();
        this.activeMediaFile = mediaFile;
        this.activeKoSrtFile = RonaSubtitleHostBridge.getKoSrtFileForMedia(mediaFile);
        this.mediaDurationMs.set(Math.max(0L, durationMs));
        this.currentPositionMs.set(0L);
        this.extractorUnsupportedForFile = false;
        this.cues.clear();
        synchronized (processedSeconds) {
            processedSeconds.clear();
        }
        loadExistingKoSrtCache();
        if (enabled && activeMediaFile != null) {
            startWorkerIfNeeded();
        }
    }

    public void updateDurationMs(long durationMs) {
        if (durationMs > 0L) {
            this.mediaDurationMs.set(durationMs);
        }
    }

    public void updatePlaybackPosition(long posMs) {
        this.currentPositionMs.set(Math.max(0L, posMs));
    }

    public void notifySeek(long targetPosMs) {
        this.currentPositionMs.set(Math.max(0L, targetPosMs));
        this.seekGeneration.incrementAndGet();
    }

    public synchronized void setEnabled(boolean enable) {
        if (this.enabled == enable) return;
        this.enabled = enable;
        if (enable) {
            if (activeMediaFile != null) {
                startWorkerIfNeeded();
            }
        } else {
            stopAndReleaseSwap(false);
            emitStatus("실시간 한글 자막 꺼짐", false, false);
        }
    }

    public String findSubtitleTextAt(long positionMs) {
        if (!enabled && cues.isEmpty()) return "";
        if (!enabled) return "";
        for (SrtCue cue : cues) {
            if (positionMs >= cue.startMs && positionMs <= cue.endMs + 180L) {
                return cue.text;
            }
        }
        return "";
    }

    public int getCachedCueCount() {
        return cues.size();
    }

    public synchronized void shutdownOnPlayerExit() {
        this.enabled = false;
        JSONObject settings = RonaSubtitleHostBridge.getMediaSettings(appContext);
        boolean autoRestore = settings.optBoolean("autoRestoreMainLlmOnExit", false);
        stopAndReleaseSwap(autoRestore);
        releaseSharedRecognizer();
    }

    private synchronized void stopWorkerOnly() {
        running = false;
        seekGeneration.incrementAndGet();
        Thread t = workerThread;
        workerThread = null;
        if (t != null) {
            t.interrupt();
        }
    }

    private synchronized void stopAndReleaseSwap(boolean restoreMainLlm) {
        stopWorkerOnly();
        if (swapHeldByThisEngine) {
            swapHeldByThisEngine = false;
            final boolean doRestore = restoreMainLlm;
            new Thread(() -> {
                try {
                    RonaSubtitleHostBridge.releaseMediaSubtitleLlmSwap(doRestore);
                } catch (Throwable ignored) {}
            }, "rona-sub-swap-release").start();
        }
    }

    private synchronized void startWorkerIfNeeded() {
        if (running || !enabled || activeMediaFile == null) return;
        running = true;
        Thread t = new Thread(this::runPipelineLoop, "rona-ko-subtitle-worker");
        t.setDaemon(true);
        workerThread = t;
        t.start();
    }

    private void emitStatus(String msg, boolean busy, boolean err) {
        Listener l = this.listener;
        if (l != null) {
            l.onStatusChanged(msg, busy, err);
        }
    }

    private void emitCueUpdated() {
        Listener l = this.listener;
        if (l != null) {
            l.onCueUpdated();
        }
    }

    // ==================== .ko.srt Loading & Saving ====================

    private void loadExistingKoSrtCache() {
        File srt = this.activeKoSrtFile;
        if (srt == null || !srt.isFile() || srt.length() <= 0L) return;
        try {
            String raw = readUtf8FileLocal(srt);
            List<SrtCue> parsed = parseSrtText(raw);
            if (!parsed.isEmpty()) {
                cues.addAll(parsed);
                synchronized (processedSeconds) {
                    for (SrtCue c : parsed) {
                        int s0 = Math.max(0, (int) (c.startMs / 1000L));
                        int s1 = Math.max(s0, (int) ((c.endMs + 999L) / 1000L));
                        processedSeconds.set(s0, s1 + 1);
                    }
                }
                emitCueUpdated();
                emitStatus("캐시된 .ko.srt 자막 로드됨 (" + parsed.size() + "줄)", false, false);
            }
        } catch (Throwable ignored) {}
    }

    public static List<SrtCue> parseSrtText(String raw) {
        List<SrtCue> out = new ArrayList<>();
        if (raw == null || raw.trim().isEmpty()) return out;
        String normalized = raw.replace("\uFEFF", "").replace("\r\n", "\n").replace('\r', '\n');
        String[] blocks = normalized.split("\n\\s*\n");
        for (String block : blocks) {
            String[] lines = block.trim().split("\n");
            if (lines.length < 2) continue;
            int timeLineIdx = -1;
            Matcher matched = null;
            for (int i = 0; i < Math.min(3, lines.length); i++) {
                Matcher m = SRT_TIME_LINE.matcher(lines[i].trim());
                if (m.find()) {
                    timeLineIdx = i;
                    matched = m;
                    break;
                }
            }
            if (timeLineIdx < 0 || matched == null || timeLineIdx + 1 >= lines.length) continue;
            long startMs = parseSrtTimestamp(matched, 1);
            long endMs = parseSrtTimestamp(matched, 5);
            StringBuilder textSb = new StringBuilder();
            for (int j = timeLineIdx + 1; j < lines.length; j++) {
                String t = lines[j].trim();
                if (t.isEmpty()) continue;
                if (textSb.length() > 0) textSb.append('\n');
                textSb.append(t);
            }
            if (textSb.length() > 0 && endMs >= startMs) {
                out.add(new SrtCue(startMs, endMs, textSb.toString()));
            }
        }
        Collections.sort(out, (a, b) -> Long.compare(a.startMs, b.startMs));
        return out;
    }

    private static long parseSrtTimestamp(Matcher m, int baseGroup) {
        long h = Long.parseLong(m.group(baseGroup));
        long min = Long.parseLong(m.group(baseGroup + 1));
        long s = Long.parseLong(m.group(baseGroup + 2));
        long ms = Long.parseLong(m.group(baseGroup + 3));
        return (((h * 60L + min) * 60L) + s) * 1000L + ms;
    }

    private static String formatSrtTimestamp(long totalMs) {
        long safe = Math.max(0L, totalMs);
        long ms = safe % 1000L;
        long totalSec = safe / 1000L;
        long sec = totalSec % 60L;
        long totalMin = totalSec / 60L;
        long min = totalMin % 60L;
        long hr = totalMin / 60L;
        return String.format(Locale.US, "%02d:%02d:%02d,%03d", hr, min, sec, ms);
    }

    private synchronized void appendCueAndPersistSrt(SrtCue newCue) {
        if (newCue == null || newCue.text == null || newCue.text.trim().isEmpty()) return;
        List<SrtCue> merged = new ArrayList<>(cues);
        // Deduplicate overlapping cue at nearly identical timestamp
        merged.removeIf(existing -> Math.abs(existing.startMs - newCue.startMs) < 600L && Math.abs(existing.endMs - newCue.endMs) < 900L);
        merged.add(newCue);
        Collections.sort(merged, (a, b) -> Long.compare(a.startMs, b.startMs));
        cues.clear();
        cues.addAll(merged);

        File srtFile = this.activeKoSrtFile;
        if (srtFile != null) {
            StringBuilder sb = new StringBuilder(merged.size() * 64);
            for (int i = 0; i < merged.size(); i++) {
                SrtCue c = merged.get(i);
                sb.append(i + 1).append('\n');
                sb.append(formatSrtTimestamp(c.startMs)).append(" --> ").append(formatSrtTimestamp(c.endMs)).append('\n');
                sb.append(c.text.trim()).append("\n\n");
            }
            writeUtf8FileAtomicLocal(srtFile, sb.toString());
        }
        emitCueUpdated();
    }

    // ==================== Main Look-Ahead ASR + Auto-Swap Translation Loop ====================

    private void runPipelineLoop() {
        List<String> recentContextLines = new ArrayList<>();
        try {
            JSONObject settings = RonaSubtitleHostBridge.getMediaSettings(appContext);
            String engine = settings.optString("translationEngine", "translategemma");
            int nCtx = Math.max(512, Math.min(1024, settings.optInt("translationContextSize", 768)));
            String sourceLang = settings.optString("sourceLanguage", "auto");
            int lookAheadSec = Math.max(10, Math.min(15, settings.optInt("lookAheadSec", 12)));

            // 1. Verify sherpa-onnx SenseVoice-small availability
            File[] asrFiles = resolveSenseVoiceFiles(appContext);
            if (asrFiles == null) {
                emitStatus("SenseVoice-small 음성인식 모델이 없습니다. 미디어 설정 탭에서 다운로드해 주세요.", false, true);
                return;
            }

            OfflineRecognizer recognizer;
            try {
                emitStatus("SenseVoice-small 온디바이스 ASR 준비 중...", true, false);
                recognizer = getOrInitRecognizer(asrFiles[0], asrFiles[1], sourceLang);
            } catch (Throwable asrErr) {
                emitStatus("SenseVoice ASR 초기화 실패: " + asrErr.getMessage(), false, true);
                return;
            }

            // 2. Prepare translation engine (Auto-Swap main LLM -> TranslateGemma 4B / local GGUF when selected)
            if ("translategemma".equals(engine) || "uncensored_gguf".equals(engine)) {
                File targetGguf = resolveTargetSubtitleGguf(appContext, settings, engine);
                if (targetGguf == null || !targetGguf.isFile()) {
                    String label = "translategemma".equals(engine) ? "TranslateGemma 4B (.gguf)" : "로컬 번역 GGUF";
                    emitStatus(label + " 모델을 rona_vault/llm_models에서 찾을 수 없습니다.", false, true);
                    return;
                }
                emitStatus("메인 LLM KV 스냅샷 저장 및 " + targetGguf.getName() + " 로드 중...", true, false);
                String swapErr = RonaSubtitleHostBridge.prepareMediaSubtitleLlmSwap(appContext, targetGguf, nCtx);
                if (swapErr != null) {
                    emitStatus("번역 LLM Auto-Swap 실패: " + swapErr, false, true);
                    return;
                }
                swapHeldByThisEngine = true;
            }

            emitStatus("실시간 한글 자막 활성화됨 (선행 +" + lookAheadSec + "초)", false, false);

            while (running && enabled && !Thread.currentThread().isInterrupted()) {
                File mediaFile = this.activeMediaFile;
                if (mediaFile == null || !mediaFile.isFile() || extractorUnsupportedForFile) {
                    Thread.sleep(400L);
                    continue;
                }

                int genAtStart = seekGeneration.get();
                long posMs = currentPositionMs.get();
                long durMs = mediaDurationMs.get();

                // Find next uncovered second in [posSec .. posSec + lookAheadSec * 2]
                int posSec = Math.max(0, (int) (posMs / 1000L));
                int maxAheadSec = posSec + lookAheadSec + 10;
                if (durMs > 0L) {
                    maxAheadSec = Math.min(maxAheadSec, (int) ((durMs + 999L) / 1000L));
                }

                int nextUncoveredSec = -1;
                synchronized (processedSeconds) {
                    for (int s = posSec; s < maxAheadSec; s++) {
                        if (!processedSeconds.get(s)) {
                            nextUncoveredSec = s;
                            break;
                        }
                    }
                }

                if (nextUncoveredSec < 0) {
                    Thread.sleep(350L);
                    continue;
                }

                long windowStartMs = nextUncoveredSec * 1000L;
                long windowDurMs = lookAheadSec * 1000L;
                if (durMs > 0L && windowStartMs + windowDurMs > durMs) {
                    windowDurMs = Math.max(1500L, durMs - windowStartMs);
                }

                emitStatus("선행 오디오 추출·음성 인식 중 (+" + lookAheadSec + "초)...", true, false);
                float[] pcm16k;
                try {
                    pcm16k = extractPcm16kMonoWindow(mediaFile, windowStartMs, windowDurMs, genAtStart);
                } catch (UnsupportedMediaExtractorException unsupported) {
                    extractorUnsupportedForFile = true;
                    emitStatus(unsupported.getMessage(), false, true);
                    continue;
                }

                if (!running || !enabled || seekGeneration.get() != genAtStart) {
                    continue;
                }

                int actualWindowSec = Math.max(1, (pcm16k != null && pcm16k.length > 0)
                    ? (int) Math.ceil(pcm16k.length / 16000.0)
                    : (int) (windowDurMs / 1000L));
                synchronized (processedSeconds) {
                    processedSeconds.set(nextUncoveredSec, nextUncoveredSec + actualWindowSec);
                }

                if (pcm16k == null || pcm16k.length < 3200) {
                    emitStatus("실시간 한글 자막 대기 중 (.ko.srt " + cues.size() + "줄)", false, false);
                    continue;
                }

                List<SpeechSegment> segments = segmentBySilenceEnergy(pcm16k, windowStartMs);
                for (SpeechSegment seg : segments) {
                    if (!running || !enabled || seekGeneration.get() != genAtStart) break;
                    String transcript = runSherpaAsr(recognizer, seg.samples16k);
                    if (transcript.isEmpty()) continue;

                    String korean;
                    if (looksAlreadyKorean(transcript) && !"ko".equals(sourceLang)) {
                        korean = transcript;
                    } else {
                        emitStatus("한글 자막 번역 중...", true, false);
                        // Re-read settings dynamically in case user switched engine
                        JSONObject liveSettings = RonaSubtitleHostBridge.getMediaSettings(appContext);
                        korean = translateUtteranceLightweight(
                            appContext,
                            transcript,
                            recentContextLines,
                            liveSettings
                        );
                    }

                    if (!running || !enabled || seekGeneration.get() != genAtStart) break;
                    String finalCueText = (korean != null && !korean.trim().isEmpty()) ? korean.trim() : transcript;
                    appendCueAndPersistSrt(new SrtCue(seg.startMs, seg.endMs, finalCueText));

                    recentContextLines.add(transcript + " => " + finalCueText);
                    while (recentContextLines.size() > 2) {
                        recentContextLines.remove(0);
                    }
                }

                if (running && enabled) {
                    emitStatus("실시간 한글 자막 동기화됨 (.ko.srt " + cues.size() + "줄)", false, false);
                }
            }
        } catch (InterruptedException ignored) {
        } catch (Throwable e) {
            emitStatus("실시간 자막 파이프라인 오류: " + e.getMessage(), false, true);
        }
    }

    // ==================== 16kHz Mono PCM Look-Ahead Extractor ====================

    private static final class UnsupportedMediaExtractorException extends Exception {
        UnsupportedMediaExtractorException(String message) {
            super(message);
        }
    }

    private float[] extractPcm16kMonoWindow(File mediaFile, long startMs, long durationMs, int expectedSeekGen)
        throws UnsupportedMediaExtractorException {
        MediaExtractor extractor = new MediaExtractor();
        MediaCodec codec = null;
        try {
            try {
                extractor.setDataSource(mediaFile.getAbsolutePath());
            } catch (Throwable dsErr) {
                throw new UnsupportedMediaExtractorException(
                    "이 컨테이너(구형 AVI/WMV 등)는 내장 선행 오디오 추출이 제한됩니다. 영상 재생은 계속 유지됩니다."
                );
            }

            int audioTrackIdx = -1;
            MediaFormat audioFormat = null;
            int trackCount = extractor.getTrackCount();
            for (int i = 0; i < trackCount; i++) {
                MediaFormat fmt = extractor.getTrackFormat(i);
                String mime = fmt.getString(MediaFormat.KEY_MIME);
                if (mime != null && mime.startsWith("audio/")) {
                    audioTrackIdx = i;
                    audioFormat = fmt;
                    break;
                }
            }

            if (audioTrackIdx < 0 || audioFormat == null) {
                return new float[0];
            }

            String mime = audioFormat.getString(MediaFormat.KEY_MIME);
            if (mime == null) return new float[0];

            extractor.selectTrack(audioTrackIdx);
            long startUs = Math.max(0L, startMs * 1000L);
            long endUs = startUs + Math.max(1000L, durationMs) * 1000L;
            extractor.seekTo(startUs, MediaExtractor.SEEK_TO_CLOSEST_SYNC);

            try {
                codec = MediaCodec.createDecoderByType(mime);
                codec.configure(audioFormat, null, null, 0);
                codec.start();
            } catch (Throwable codecErr) {
                throw new UnsupportedMediaExtractorException(
                    "이 오디오 코덱(" + mime + ")은 하드웨어 선행 디코딩이 지원되지 않습니다. 재생은 정상 유지됩니다."
                );
            }

            int srcSampleRate = audioFormat.containsKey(MediaFormat.KEY_SAMPLE_RATE)
                ? audioFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                : 44100;
            int channelCount = audioFormat.containsKey(MediaFormat.KEY_CHANNEL_COUNT)
                ? Math.max(1, audioFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT))
                : 2;
            int pcmEncoding = AudioFormat.ENCODING_PCM_16BIT;
            if (audioFormat.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                pcmEncoding = audioFormat.getInteger(MediaFormat.KEY_PCM_ENCODING);
            }

            int maxOutSamples = (int) (((durationMs + 2000L) * 16000L) / 1000L);
            float[] out16k = new float[Math.max(16000, maxOutSamples)];
            int outWritePos = 0;

            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            boolean inputDone = false;
            boolean outputDone = false;

            while (!outputDone && running && enabled && seekGeneration.get() == expectedSeekGen) {
                if (!inputDone) {
                    int inIdx = codec.dequeueInputBuffer(8_000L);
                    if (inIdx >= 0) {
                        ByteBuffer inBuf = codec.getInputBuffer(inIdx);
                        if (inBuf != null) {
                            int sampleSize = extractor.readSampleData(inBuf, 0);
                            long sampleTimeUs = extractor.getSampleTime();
                            if (sampleSize < 0 || (sampleTimeUs > endUs + 500_000L)) {
                                codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                                inputDone = true;
                            } else {
                                codec.queueInputBuffer(inIdx, 0, sampleSize, Math.max(0L, sampleTimeUs), 0);
                                extractor.advance();
                            }
                        }
                    }
                }

                int outIdx = codec.dequeueOutputBuffer(info, 8_000L);
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    MediaFormat outFmt = codec.getOutputFormat();
                    if (outFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                        srcSampleRate = Math.max(8000, outFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE));
                    }
                    if (outFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                        channelCount = Math.max(1, outFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT));
                    }
                    if (outFmt.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                        pcmEncoding = outFmt.getInteger(MediaFormat.KEY_PCM_ENCODING);
                    }
                } else if (outIdx >= 0) {
                    ByteBuffer outBuf = codec.getOutputBuffer(outIdx);
                    if (outBuf != null && info.size > 0 && info.presentationTimeUs + 250_000L >= startUs) {
                        outBuf.position(info.offset);
                        outBuf.limit(info.offset + info.size);
                        outBuf.order(ByteOrder.LITTLE_ENDIAN);

                        float[] monoChunk = decodeToMonoFloat(outBuf, info.size, channelCount, pcmEncoding);
                        if (monoChunk.length > 0) {
                            // Trim leading frames if presentationTimeUs started slightly before startUs
                            int skipFrames = 0;
                            if (info.presentationTimeUs < startUs) {
                                long diffUs = startUs - info.presentationTimeUs;
                                skipFrames = (int) Math.min(monoChunk.length, (diffUs * srcSampleRate) / 1_000_000L);
                            }
                            if (skipFrames < monoChunk.length) {
                                outWritePos = resampleAppendTo16k(
                                    monoChunk,
                                    skipFrames,
                                    monoChunk.length - skipFrames,
                                    srcSampleRate,
                                    out16k,
                                    outWritePos
                                );
                            }
                        }
                    }
                    codec.releaseOutputBuffer(outIdx, false);
                    if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                        || info.presentationTimeUs >= endUs
                        || outWritePos >= out16k.length - 160) {
                        outputDone = true;
                    }
                }
            }

            if (outWritePos <= 0) return new float[0];
            float[] trimmed = new float[outWritePos];
            System.arraycopy(out16k, 0, trimmed, 0, outWritePos);
            return trimmed;
        } catch (UnsupportedMediaExtractorException e) {
            throw e;
        } catch (Throwable e) {
            throw new UnsupportedMediaExtractorException(
                "오디오 스트림 선행 추출 제한 (" + e.getClass().getSimpleName() + "). 재생은 계속 유지됩니다."
            );
        } finally {
            if (codec != null) {
                try { codec.stop(); } catch (Throwable ignored) {}
                try { codec.release(); } catch (Throwable ignored) {}
            }
            try { extractor.release(); } catch (Throwable ignored) {}
        }
    }

    private static float[] decodeToMonoFloat(ByteBuffer buf, int byteCount, int channels, int pcmEncoding) {
        if (pcmEncoding == AudioFormat.ENCODING_PCM_FLOAT) {
            int totalFloats = byteCount / 4;
            int frames = totalFloats / channels;
            if (frames <= 0) return new float[0];
            float[] mono = new float[frames];
            for (int f = 0; f < frames; f++) {
                float sum = 0f;
                for (int c = 0; c < channels; c++) {
                    sum += buf.getFloat();
                }
                float avg = sum / channels;
                mono[f] = Math.max(-1.0f, Math.min(1.0f, avg));
            }
            return mono;
        }
        // Default: ENCODING_PCM_16BIT
        int totalShorts = byteCount / 2;
        int frames = totalShorts / channels;
        if (frames <= 0) return new float[0];
        float[] mono = new float[frames];
        for (int f = 0; f < frames; f++) {
            float sum = 0f;
            for (int c = 0; c < channels; c++) {
                sum += buf.getShort() / 32768.0f;
            }
            float avg = sum / channels;
            mono[f] = Math.max(-1.0f, Math.min(1.0f, avg));
        }
        return mono;
    }

    private static int resampleAppendTo16k(
        float[] srcMono,
        int srcOffset,
        int srcLen,
        int srcRate,
        float[] dst16k,
        int dstPos
    ) {
        if (srcLen <= 0 || dstPos >= dst16k.length) return dstPos;
        if (srcRate == 16000) {
            int copy = Math.min(srcLen, dst16k.length - dstPos);
            System.arraycopy(srcMono, srcOffset, dst16k, dstPos, copy);
            return dstPos + copy;
        }
        double ratio = (double) srcRate / 16000.0;
        int outCount = (int) Math.floor(srcLen / ratio);
        int maxCopy = Math.min(outCount, dst16k.length - dstPos);
        for (int i = 0; i < maxCopy; i++) {
            double srcIdx = srcOffset + (i * ratio);
            int i0 = (int) srcIdx;
            int i1 = Math.min(srcOffset + srcLen - 1, i0 + 1);
            float frac = (float) (srcIdx - i0);
            dst16k[dstPos + i] = srcMono[i0] * (1.0f - frac) + srcMono[i1] * frac;
        }
        return dstPos + maxCopy;
    }

    // ==================== Energy / Silence Utterance Segmentation ====================

    private static List<SpeechSegment> segmentBySilenceEnergy(float[] pcm16k, long baseStartMs) {
        List<SpeechSegment> out = new ArrayList<>();
        final int frameSamples = 320; // 20ms @ 16kHz
        final int totalFrames = pcm16k.length / frameSamples;
        if (totalFrames <= 5) return out;

        final float speechRmsThreshold = 0.011f;
        final int minSpeechFrames = 35; // 700ms
        final int maxSpeechFrames = 300; // 6.0s
        final int silenceBreakFrames = 16; // 320ms pause splits utterance

        int segStartFrame = -1;
        int silenceRun = 0;
        int voicedCount = 0;

        for (int f = 0; f < totalFrames; f++) {
            int off = f * frameSamples;
            double sumSq = 0.0;
            for (int i = 0; i < frameSamples; i++) {
                float v = pcm16k[off + i];
                sumSq += v * v;
            }
            float rms = (float) Math.sqrt(sumSq / frameSamples);
            boolean isVoiced = rms >= speechRmsThreshold;

            if (segStartFrame < 0) {
                if (isVoiced) {
                    segStartFrame = Math.max(0, f - 3);
                    silenceRun = 0;
                    voicedCount = 1;
                }
            } else {
                if (isVoiced) {
                    voicedCount++;
                    silenceRun = 0;
                } else {
                    silenceRun++;
                }
                int curLen = f - segStartFrame + 1;
                if ((silenceRun >= silenceBreakFrames && curLen >= minSpeechFrames) || curLen >= maxSpeechFrames) {
                    int endFrame = Math.min(totalFrames, f + 2);
                    if (voicedCount >= 10) {
                        addSegmentSlice(out, pcm16k, baseStartMs, segStartFrame, endFrame, frameSamples);
                    }
                    segStartFrame = -1;
                    silenceRun = 0;
                    voicedCount = 0;
                } else if (silenceRun >= silenceBreakFrames * 2 && voicedCount < 8) {
                    // Brief click/noise burst -> discard
                    segStartFrame = -1;
                    silenceRun = 0;
                    voicedCount = 0;
                }
            }
        }

        if (segStartFrame >= 0 && voicedCount >= 10) {
            addSegmentSlice(out, pcm16k, baseStartMs, segStartFrame, totalFrames, frameSamples);
        }
        return out;
    }

    private static void addSegmentSlice(
        List<SpeechSegment> out,
        float[] pcm16k,
        long baseStartMs,
        int startFrame,
        int endFrame,
        int frameSamples
    ) {
        int sIdx = Math.max(0, startFrame * frameSamples);
        int eIdx = Math.min(pcm16k.length, endFrame * frameSamples);
        if (eIdx - sIdx < 4800) return; // < 300ms
        float[] slice = new float[eIdx - sIdx];
        System.arraycopy(pcm16k, sIdx, slice, 0, slice.length);
        long sMs = baseStartMs + (sIdx * 1000L) / 16000L;
        long eMs = baseStartMs + (eIdx * 1000L) / 16000L;
        out.add(new SpeechSegment(sMs, Math.max(sMs + 600L, eMs), slice));
    }

    // ==================== sherpa-onnx SenseVoice-small ASR ====================

    public static File[] resolveSenseVoiceFiles(Context ctx) {
        List<File> searchDirs = new ArrayList<>();
        File asrRoot = getRonaVaultAsrModelsDirLocal(ctx);
        if (asrRoot != null) {
            searchDirs.add(new File(asrRoot, SENSEVOICE_DIR_NAME));
            searchDirs.add(asrRoot);
        }
        File llmRoot = RonaVaultContract.getKoraVaultSubDir(ctx, RonaVaultContract.KORA_VAULT_LLM_MODELS_SUBDIR);
        if (llmRoot != null) {
            searchDirs.add(new File(llmRoot, SENSEVOICE_DIR_NAME));
        }
        File legacyAsr = RonaVaultContract.getLegacyKoraVaultSubDir(ctx, RonaVaultContract.KORA_VAULT_ASR_MODELS_SUBDIR);
        if (legacyAsr != null) {
            searchDirs.add(new File(legacyAsr, SENSEVOICE_DIR_NAME));
        }

        for (File dir : searchDirs) {
            if (dir == null || !dir.isDirectory()) continue;
            File tokens = new File(dir, "tokens.txt");
            if (!tokens.isFile() || tokens.length() < 1024L) continue;
            File int8Model = new File(dir, "model.int8.onnx");
            if (int8Model.isFile() && int8Model.length() > 10L * 1024L * 1024L) {
                return new File[] { int8Model, tokens };
            }
            File fp32Model = new File(dir, "model.onnx");
            if (fp32Model.isFile() && fp32Model.length() > 10L * 1024L * 1024L) {
                return new File[] { fp32Model, tokens };
            }
        }
        return null;
    }

    private static OfflineRecognizer getOrInitRecognizer(File modelFile, File tokensFile, String language) {
        synchronized (RECOGNIZER_LOCK) {
            String cleanLang = (language == null || language.isEmpty()) ? "auto" : language;
            String sig = modelFile.getAbsolutePath() + "|" + tokensFile.getAbsolutePath() + "|" + cleanLang;
            if (sSharedRecognizer != null && sig.equals(sLoadedRecognizerSignature)) {
                return sSharedRecognizer;
            }
            if (sSharedRecognizer != null) {
                try { sSharedRecognizer.release(); } catch (Throwable ignored) {}
                sSharedRecognizer = null;
            }

            OfflineSenseVoiceModelConfig sv = new OfflineSenseVoiceModelConfig();
            sv.setModel(modelFile.getAbsolutePath());
            sv.setLanguage(cleanLang);
            sv.setUseInverseTextNormalization(true);

            OfflineModelConfig mc = new OfflineModelConfig();
            mc.setSenseVoice(sv);
            mc.setTokens(tokensFile.getAbsolutePath());
            mc.setNumThreads(Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors() / 2)));
            mc.setProvider("cpu");
            mc.setDebug(false);

            FeatureConfig fc = new FeatureConfig();
            fc.setSampleRate(16000);
            fc.setFeatureDim(80);

            OfflineRecognizerConfig rc = new OfflineRecognizerConfig();
            rc.setFeatConfig(fc);
            rc.setModelConfig(mc);
            rc.setDecodingMethod("greedy_search");

            OfflineRecognizer rec = new OfflineRecognizer(null, rc);
            sSharedRecognizer = rec;
            sLoadedRecognizerSignature = sig;
            return rec;
        }
    }

    private static void releaseSharedRecognizer() {
        synchronized (RECOGNIZER_LOCK) {
            if (sSharedRecognizer != null) {
                try { sSharedRecognizer.release(); } catch (Throwable ignored) {}
                sSharedRecognizer = null;
                sLoadedRecognizerSignature = "";
            }
        }
    }

    private static String runSherpaAsr(OfflineRecognizer recognizer, float[] samples16k) {
        synchronized (RECOGNIZER_LOCK) {
            OfflineStream stream = null;
            try {
                stream = recognizer.createStream();
                stream.acceptWaveform(samples16k, 16000);
                recognizer.decode(stream);
                OfflineRecognizerResult res = recognizer.getResult(stream);
                String raw = res != null ? res.getText() : "";
                if (raw == null) return "";
                String cleaned = SENSEVOICE_TAG_PATTERN.matcher(raw).replaceAll("").trim();
                return cleaned;
            } catch (Throwable ignored) {
                return "";
            } finally {
                if (stream != null) {
                    try { stream.release(); } catch (Throwable ignored) {}
                }
            }
        }
    }

    public static void downloadSenseVoiceSmallModel(
        Context ctx,
        AtomicBoolean cancelFlag,
        DownloadProgressCallback progressCb
    ) throws Exception {
        if (!sAsrDownloading.compareAndSet(false, true)) {
            throw new IOException("SenseVoice-small 다운로드가 이미 진행 중입니다.");
        }
        try {
            File asrRoot = getRonaVaultAsrModelsDirLocal(ctx);
            if (asrRoot == null) throw new IOException("rona_vault/asr_models 저장소에 접근할 수 없습니다.");
            File targetDir = new File(asrRoot, SENSEVOICE_DIR_NAME);
            if (!targetDir.exists() && !targetDir.mkdirs()) {
                throw new IOException("SenseVoice 모델 폴더를 생성할 수 없습니다.");
            }
            RonaVaultContract.ensureNoMediaSilent(targetDir);

            File tokensFile = new File(targetDir, "tokens.txt");
            File modelFile = new File(targetDir, "model.int8.onnx");

            if (progressCb != null) progressCb.onProgress("tokens.txt 다운로드 중...", 1, 0.0, 238.0);
            downloadWithFallbackUrls(SENSEVOICE_TOKENS_URLS, tokensFile, cancelFlag, null, 0L, 1024L);

            downloadWithFallbackUrls(
                SENSEVOICE_MODEL_URLS,
                modelFile,
                cancelFlag,
                (downloaded, total) -> {
                    if (progressCb != null) {
                        double dlMb = Math.round((downloaded / (1024.0 * 1024.0)) * 10.0) / 10.0;
                        double totMb = total > 0L
                            ? Math.round((total / (1024.0 * 1024.0)) * 10.0) / 10.0
                            : 238.0;
                        int pct = total > 0L ? (int) Math.min(99L, (downloaded * 100L) / total) : 50;
                        progressCb.onProgress("SenseVoice-small (int8) 다운로드 중...", Math.max(2, pct), dlMb, totMb);
                    }
                },
                0L,
                20L * 1024L * 1024L
            );

            if (progressCb != null) progressCb.onProgress("다운로드 완료", 100, 238.0, 238.0);
        } finally {
            sAsrDownloading.set(false);
        }
    }

    private interface RawByteProgress {
        void onBytes(long downloaded, long total);
    }

    private static void downloadWithFallbackUrls(
        String[] urls,
        File destFile,
        AtomicBoolean cancelFlag,
        RawByteProgress byteProgress,
        long ignoredOffset,
        long minValidBytes
    ) throws Exception {
        if (destFile.isFile() && destFile.length() >= minValidBytes) {
            return;
        }
        File partFile = new File(destFile.getParentFile(), "." + destFile.getName() + ".part");
        Exception lastErr = null;
        for (String urlStr : urls) {
            if (cancelFlag != null && cancelFlag.get()) {
                throw new IOException("다운로드가 취소되었습니다.");
            }
            HttpURLConnection conn = null;
            try {
                conn = (HttpURLConnection) new URL(urlStr).openConnection();
                conn.setInstanceFollowRedirects(true);
                conn.setConnectTimeout(20_000);
                conn.setReadTimeout(45_000);
                conn.setRequestProperty("User-Agent", "RONA-Media-ASR/1.0");
                int code = conn.getResponseCode();
                // Handle cross-host 301/302/307 redirects explicitly (e.g. HuggingFace Xet/LFS CDN)
                int redirects = 0;
                while ((code == 301 || code == 302 || code == 303 || code == 307 || code == 308) && redirects < 6) {
                    String loc = conn.getHeaderField("Location");
                    conn.disconnect();
                    if (loc == null || loc.isEmpty()) break;
                    conn = (HttpURLConnection) new URL(loc).openConnection();
                    conn.setConnectTimeout(20_000);
                    conn.setReadTimeout(45_000);
                    conn.setRequestProperty("User-Agent", "RONA-Media-ASR/1.0");
                    code = conn.getResponseCode();
                    redirects++;
                }
                if (code < 200 || code >= 300) {
                    throw new IOException("HTTP " + code);
                }
                long totalLen = conn.getContentLengthLong();
                try (InputStream in = new BufferedInputStream(conn.getInputStream(), 131072);
                     OutputStream out = new BufferedOutputStream(new FileOutputStream(partFile), 131072)) {
                    byte[] buf = new byte[65536];
                    long downloaded = 0L;
                    long lastEmitAt = 0L;
                    int n;
                    while ((n = in.read(buf)) > 0) {
                        if (cancelFlag != null && cancelFlag.get()) {
                            throw new IOException("다운로드가 취소되었습니다.");
                        }
                        out.write(buf, 0, n);
                        downloaded += n;
                        long now = System.currentTimeMillis();
                        if (byteProgress != null && now - lastEmitAt >= 200L) {
                            lastEmitAt = now;
                            byteProgress.onBytes(downloaded, totalLen);
                        }
                    }
                    out.flush();
                }
                if (partFile.length() < minValidBytes) {
                    throw new IOException("다운로드된 파일 크기가 비정상입니다 (" + partFile.length() + " bytes)");
                }
                if (destFile.exists()) {
                    //noinspection ResultOfMethodCallIgnored
                    destFile.delete();
                }
                if (!partFile.renameTo(destFile)) {
                    throw new IOException("모델 파일 저장 실패: " + destFile.getName());
                }
                return;
            } catch (Exception e) {
                lastErr = e;
                //noinspection ResultOfMethodCallIgnored
                partFile.delete();
                if (cancelFlag != null && cancelFlag.get()) throw e;
            } finally {
                if (conn != null) conn.disconnect();
            }
        }
        throw lastErr != null ? lastErr : new IOException("모델 다운로드 실패");
    }

    // ==================== Subtitle Model Discovery & Lightweight Translation ====================

    public static JSONObject buildSubtitleEngineStatus(Context ctx) throws Exception {
        File[] asrFiles = resolveSenseVoiceFiles(ctx);
        File asrDir = getRonaVaultAsrModelsDirLocal(ctx);
        File senseDir = asrDir != null ? new File(asrDir, SENSEVOICE_DIR_NAME) : null;

        List<File> allGgufs = collectVaultLlmGgufFiles(ctx);
        JSONArray tgArr = new JSONArray();
        JSONArray ggufArr = new JSONArray();
        for (File f : allGgufs) {
            JSONObject entry = new JSONObject();
            entry.put("name", f.getName());
            entry.put("path", f.getAbsolutePath());
            entry.put("sizeBytes", f.length());
            ggufArr.put(entry);
            String lower = f.getName().toLowerCase(Locale.ROOT);
            if (lower.contains("translategemma") || (lower.contains("translate") && lower.contains("gemma"))) {
                tgArr.put(entry);
            }
        }

        JSONObject status = new JSONObject();
        status.put("asrReady", asrFiles != null);
        status.put("asrModelDir", senseDir != null ? senseDir.getAbsolutePath() : "");
        status.put("asrModelName", asrFiles != null ? asrFiles[0].getName() : "SenseVoice-small (int8)");
        status.put("asrDownloading", sAsrDownloading.get());
        status.put("translateGemmaReady", tgArr.length() > 0);
        status.put("translateGemmaCandidates", tgArr);
        status.put("ggufCandidates", ggufArr);
        status.put("aiCoreAvailable", RonaSubtitleHostBridge.isAiCoreAvailable());
        status.put("activeSwapModel", RonaSubtitleHostBridge.getActiveMediaSwapModelName());
        status.put("savedMainSlotSnapshot", RonaSubtitleHostBridge.hasSavedMainSlotSnapshot());
        return status;
    }

    public static List<File> collectVaultLlmGgufFiles(Context ctx) {
        List<File> out = new ArrayList<>();
        File[] roots = new File[] {
            RonaVaultContract.getKoraVaultSubDir(ctx, RonaVaultContract.KORA_VAULT_LLM_MODELS_SUBDIR),
            RonaVaultContract.getLegacyKoraVaultSubDir(ctx, RonaVaultContract.KORA_VAULT_LLM_MODELS_SUBDIR)
        };
        for (File root : roots) {
            if (root == null || !root.isDirectory()) continue;
            File[] files = root.listFiles();
            if (files == null) continue;
            for (File f : files) {
                if (!f.isFile()) continue;
                String lower = f.getName().toLowerCase(Locale.ROOT);
                if (!lower.endsWith(".gguf") || lower.contains("mmproj")) continue;
                out.add(f);
            }
        }
        Collections.sort(out, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
        return out;
    }

    private static File resolveTargetSubtitleGguf(Context ctx, JSONObject settings, String engine) {
        if ("uncensored_gguf".equals(engine)) {
            String explicit = settings.optString("uncensoredGgufModelPath", "").trim();
            if (!explicit.isEmpty()) {
                File f = new File(explicit);
                if (f.isFile()) return f;
            }
        } else {
            String explicitTg = settings.optString("translateGemmaModelPath", "").trim();
            if (!explicitTg.isEmpty()) {
                File f = new File(explicitTg);
                if (f.isFile()) return f;
            }
        }

        List<File> allGgufs = collectVaultLlmGgufFiles(ctx);
        // Prefer TranslateGemma 4B Q4_K_M or Q4_0 first
        File bestTg = null;
        int bestScore = -1;
        for (File f : allGgufs) {
            String lower = f.getName().toLowerCase(Locale.ROOT);
            if ("translategemma".equals(engine)) {
                if (!lower.contains("translategemma") && !(lower.contains("translate") && lower.contains("gemma"))) {
                    continue;
                }
            }
            int score = 10;
            if (lower.contains("translategemma")) score += 50;
            if (lower.contains("4b")) score += 30;
            if (lower.contains("q4_k_m")) score += 20;
            else if (lower.contains("q4_0")) score += 18;
            if (f.length() <= 3_800_000_000L) score += 10; // Fits ~3.5-4GB RAM budget cleanly
            if (score > bestScore) {
                bestScore = score;
                bestTg = f;
            }
        }
        return bestTg;
    }

    private static boolean looksAlreadyKorean(String text) {
        if (text == null || text.isEmpty()) return false;
        int hangul = 0;
        int letters = 0;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (Character.isLetter(c)) {
                letters++;
                if ((c >= 0xAC00 && c <= 0xD7A3) || (c >= 0x3131 && c <= 0x318E)) {
                    hangul++;
                }
            }
        }
        return letters > 0 && ((double) hangul / (double) letters) >= 0.65;
    }

    /**
     * Lightweight subtitle-only translation call:
     * - Strictly blocks ALL RP system prompts, character personas, and LTM/RAG injections.
     * - Passes ONLY previous 1~2 subtitle lines for natural pronoun/tone continuity + current line.
     */
    private static String translateUtteranceLightweight(
        Context ctx,
        String sourceText,
        List<String> prev1To2Lines,
        JSONObject settings
    ) {
        String engine = settings.optString("translationEngine", "translategemma");
        StringBuilder userPrompt = new StringBuilder();
        if (prev1To2Lines != null && !prev1To2Lines.isEmpty()) {
            userPrompt.append("[직전 자막 문맥 (참고용, 다시 번역하지 말 것)]\n");
            for (String p : prev1To2Lines) {
                userPrompt.append("- ").append(p).append('\n');
            }
            userPrompt.append('\n');
        }
        userPrompt.append("[현재 대사 (자연스러운 한국어 구어체 자막 1줄로만 번역하고 부연 설명 없이 번역문만 출력)]\n");
        userPrompt.append(sourceText);

        String minimalSysPrompt =
            "You are a concise subtitle translator. Translate ONLY the current spoken line into natural Korean subtitles. Output ONLY the Korean translation with no notes, quotes, or prefixes.";

        try {
            if ("aicore".equals(engine)) {
                String aiRes = RonaSubtitleHostBridge.translateViaAiCoreLightweight(
                    minimalSysPrompt + "\n\n" + userPrompt
                );
                if (aiRes != null && !aiRes.trim().isEmpty()) {
                    return cleanSubtitleOutput(aiRes);
                }
            } else if ("remote_api".equals(engine)) {
                String apiUrl = settings.optString("remoteApiBaseUrl", "").trim();
                String apiKey = settings.optString("remoteApiKey", "").trim();
                String apiModel = settings.optString("remoteApiModel", "").trim();
                if (!apiUrl.isEmpty()) {
                    String remoteRes = callOpenAiCompatibleChat(
                        normalizeChatCompletionsEndpoint(apiUrl),
                        apiKey,
                        apiModel.isEmpty() ? "gpt-4o-mini" : apiModel,
                        minimalSysPrompt,
                        userPrompt.toString()
                    );
                    if (!remoteRes.isEmpty()) {
                        return cleanSubtitleOutput(remoteRes);
                    }
                }
            } else {
                // Local llama-server (TranslateGemma 4B or uncensored GGUF with fixed n_ctx 512~1024)
                String endpoint = RonaSubtitleHostBridge.getLocalLlamaCompletionsUrl();
                String token = RonaSubtitleHostBridge.getLocalLlamaBearerToken();
                if (!endpoint.isEmpty()) {
                    String localRes = callOpenAiCompatibleChat(
                        endpoint,
                        token,
                        "subtitle-local",
                        minimalSysPrompt,
                        userPrompt.toString()
                    );
                    if (!localRes.isEmpty()) {
                        return cleanSubtitleOutput(localRes);
                    }
                }
            }
        } catch (Throwable ignored) {}
        return sourceText;
    }

    private static String normalizeChatCompletionsEndpoint(String baseUrl) {
        String clean = baseUrl.trim().replaceAll("/+$", "");
        if (clean.endsWith("/chat/completions")) return clean;
        if (clean.endsWith("/v1")) return clean + "/chat/completions";
        return clean + "/v1/chat/completions";
    }

    private static String callOpenAiCompatibleChat(
        String completionsUrl,
        String bearerKey,
        String model,
        String sysPrompt,
        String userContent
    ) throws Exception {
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL(completionsUrl).openConnection();
            conn.setRequestMethod("POST");
            conn.setConnectTimeout(8_000);
            conn.setReadTimeout(20_000);
            conn.setDoOutput(true);
            conn.setRequestProperty("Content-Type", "application/json; charset=UTF-8");
            if (bearerKey != null && !bearerKey.isEmpty()) {
                conn.setRequestProperty("Authorization", "Bearer " + bearerKey);
            }

            JSONArray msgs = new JSONArray();
            msgs.put(new JSONObject().put("role", "system").put("content", sysPrompt));
            msgs.put(new JSONObject().put("role", "user").put("content", userContent));

            JSONObject body = new JSONObject();
            body.put("model", model);
            body.put("messages", msgs);
            body.put("temperature", 0.2);
            body.put("max_tokens", 160);
            body.put("stream", false);

            byte[] payload = body.toString().getBytes(StandardCharsets.UTF_8);
            try (OutputStream os = conn.getOutputStream()) {
                os.write(payload);
                os.flush();
            }

            int code = conn.getResponseCode();
            if (code < 200 || code >= 300) return "";
            StringBuilder respSb = new StringBuilder();
            try (BufferedReader br = new BufferedReader(new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) respSb.append(line);
            }
            JSONObject json = new JSONObject(respSb.toString());
            JSONArray choices = json.optJSONArray("choices");
            if (choices != null && choices.length() > 0) {
                JSONObject first = choices.optJSONObject(0);
                JSONObject msg = first != null ? first.optJSONObject("message") : null;
                if (msg != null) {
                    return msg.optString("content", "").trim();
                }
            }
            return "";
        } finally {
            if (conn != null) conn.disconnect();
        }
    }

    private static String cleanSubtitleOutput(String raw) {
        if (raw == null) return "";
        // Strip <think>...</think> if any model emits reasoning tags
        String out = raw.replaceAll("(?s)<think>.*?</think>", "").trim();
        if ((out.startsWith("\"") && out.endsWith("\"")) || (out.startsWith("'") && out.endsWith("'"))) {
            out = out.substring(1, out.length() - 1).trim();
        }
        return out;
    }

    private static File getRonaVaultAsrModelsDirLocal(Context ctx) {
        File dir = RonaVaultContract.getKoraVaultSubDir(ctx, RonaVaultContract.KORA_VAULT_ASR_MODELS_SUBDIR);
        if (dir != null) {
            RonaVaultContract.ensureNoMediaSilent(dir);
            return dir;
        }
        if (ctx == null) return null;
        File fallback = new File(new File(ctx.getFilesDir(), RonaVaultContract.RONA_VAULT_DIR), RonaVaultContract.KORA_VAULT_ASR_MODELS_SUBDIR);
        RonaVaultContract.ensureNoMediaSilent(fallback.getParentFile());
        RonaVaultContract.ensureNoMediaSilent(fallback);
        return fallback;
    }

    private static String readUtf8FileLocal(File file) throws IOException {
        if (file == null || !file.isFile()) return "";
        StringBuilder sb = new StringBuilder((int) Math.min(file.length(), 65536L));
        try (BufferedReader br = new BufferedReader(new InputStreamReader(new FileInputStream(file), StandardCharsets.UTF_8))) {
            char[] buf = new char[4096];
            int n;
            while ((n = br.read(buf)) >= 0) {
                sb.append(buf, 0, n);
            }
        }
        return sb.toString();
    }

    private static void writeUtf8FileAtomicLocal(File file, String content) {
        if (file == null) return;
        try {
            File parent = file.getParentFile();
            if (parent != null && !parent.exists()) {
                //noinspection ResultOfMethodCallIgnored
                parent.mkdirs();
            }
            File tmp = new File(parent, file.getName() + ".tmp");
            try (FileOutputStream fos = new FileOutputStream(tmp)) {
                fos.write((content != null ? content : "").getBytes(StandardCharsets.UTF_8));
                fos.flush();
            }
            if (!tmp.renameTo(file)) {
                try (FileOutputStream fos = new FileOutputStream(file)) {
                    fos.write((content != null ? content : "").getBytes(StandardCharsets.UTF_8));
                    fos.flush();
                }
                //noinspection ResultOfMethodCallIgnored
                tmp.delete();
            }
        } catch (Throwable ignored) {}
    }
}
