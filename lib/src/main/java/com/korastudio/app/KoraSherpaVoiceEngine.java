package com.korastudio.app;

import android.annotation.SuppressLint;
import android.content.Context;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.AudioTrack;
import android.media.MediaRecorder;
import com.k2fsa.sherpa.onnx.EndpointConfig;
import com.k2fsa.sherpa.onnx.EndpointRule;
import com.k2fsa.sherpa.onnx.FeatureConfig;
import com.k2fsa.sherpa.onnx.GeneratedAudio;
import com.k2fsa.sherpa.onnx.GenerationConfig;
import com.k2fsa.sherpa.onnx.OfflineModelConfig;
import com.k2fsa.sherpa.onnx.OfflineQwen3AsrModelConfig;
import com.k2fsa.sherpa.onnx.OfflineRecognizer;
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig;
import com.k2fsa.sherpa.onnx.OfflineRecognizerResult;
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig;
import com.k2fsa.sherpa.onnx.OfflineStream;
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig;
import com.k2fsa.sherpa.onnx.OfflineTts;
import com.k2fsa.sherpa.onnx.OfflineTtsConfig;
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig;
import com.k2fsa.sherpa.onnx.OfflineTtsSupertonicModelConfig;
import com.k2fsa.sherpa.onnx.OnlineModelConfig;
import com.k2fsa.sherpa.onnx.OnlineRecognizer;
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig;
import com.k2fsa.sherpa.onnx.OnlineRecognizerResult;
import com.k2fsa.sherpa.onnx.OnlineStream;
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig;
import com.k2fsa.sherpa.onnx.SileroVadModelConfig;
import com.k2fsa.sherpa.onnx.SpeechSegment;
import com.k2fsa.sherpa.onnx.Vad;
import com.k2fsa.sherpa.onnx.VadModelConfig;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Pattern;

/**
 * ML Kit 독립형 안드로이드 온디바이스 한국어 음성 인식(STT) · 음성 합성(TTS) 엔진.
 * rona-engine-asr에 내장된 sherpa-onnx v2.0.3 네이티브 라이브러리를 직접 사용해
 * 보조 모델(ML Kit / AI Core)을 완전히 끈 상태에서도 100% 단독 동작합니다.
 */
public final class KoraSherpaVoiceEngine {
    public static final String MODEL_ZIPFORMER_KO = "zipformer-ko";
    public static final String MODEL_STREAMING_ZIPFORMER_KO = "streaming-zipformer-ko";
    public static final String MODEL_QWEN3_ASR = "qwen3-asr-0.6b";
    public static final String MODEL_SENSEVOICE_KO = "sensevoice-ko-2024-07-17";
    public static final String MODEL_SUPERTONIC3_KO = "supertonic-3-ko";
    public static final String MODEL_SILERO_VAD = "silero_vad.onnx";

    private static final int STT_SAMPLE_RATE = 16000;
    private static final int VAD_WINDOW_SAMPLES = 512;
    private static final int TTS_DEFAULT_SAMPLE_RATE = 44100;
    private static final int TTS_SUBCHUNK_MAX_CHARS = 90;
    private static final int MAX_HTTP_REDIRECTS = 6;

    private static final Pattern SENSEVOICE_TAG_PATTERN = Pattern.compile("<\\|[^|>]+\\|>");
    private static final Pattern[] KOREAN_HALLUCINATION_PATTERNS = new Pattern[] {
        Pattern.compile("^mbc\\s*뉴스(?:\\s*[가-힣]{1,6}(?:입니다)?)?$", Pattern.CASE_INSENSITIVE),
        Pattern.compile("^시청\\s*해\\s*주셔서\\s*감사합니다$"),
        Pattern.compile("^구독과\\s*좋아요(?:\\s*(?:부탁드립니다|눌러주세요|감사합니다|알림\\s*설정까지))?$"),
        Pattern.compile("^자막\\s*제공(?:\\s*(?:및\\s*광고\\s*문의|배달의민족|한국어))?$"),
        Pattern.compile("^진행에\\s*[가-힣\\s]{0,12}$"),
    };

    public interface DownloadProgressCallback {
        void onProgress(String modelId, String phase, int percent, double downloadedMb, double totalMb);
    }

    public interface SpeechListener {
        void onPartial(String text);
        void onFinal(String text);
        void onAudioLevel(int level);
        void onCompleted();
        void onError(String errorCode, String message);
    }

    public interface TtsListener {
        void onStarted(int sampleRate);
        void onProgress(int chunkIndex, int totalSamples);
        void onCompleted();
        void onStopped();
        void onError(String errorCode, String message);
    }

    private static final class FileDownloadSpec {
        final String relativePath;
        final String[] candidateUrls;

        FileDownloadSpec(String relativePath, String... candidateUrls) {
            this.relativePath = relativePath;
            this.candidateUrls = candidateUrls;
        }
    }

    private static final class ModelCatalogEntry {
        final String id;
        final String name;
        final String kind; // "stt" | "tts" | "vad"
        final boolean recommended;
        final String sizeHint;
        final String description;
        final FileDownloadSpec[] files;

        ModelCatalogEntry(
            String id,
            String name,
            String kind,
            boolean recommended,
            String sizeHint,
            String description,
            FileDownloadSpec[] files
        ) {
            this.id = id;
            this.name = name;
            this.kind = kind;
            this.recommended = recommended;
            this.sizeHint = sizeHint;
            this.description = description;
            this.files = files;
        }
    }

    private static final Map<String, ModelCatalogEntry> CATALOG = buildCatalog();

    private static Map<String, ModelCatalogEntry> buildCatalog() {
        Map<String, ModelCatalogEntry> m = new LinkedHashMap<>();

        m.put(MODEL_ZIPFORMER_KO, new ModelCatalogEntry(
            MODEL_ZIPFORMER_KO,
            "Zipformer 한국어 경량 음성 인식",
            "stt",
            true,
            "약 73 MB",
            "모바일 기본 추천 한국어 자유발화 음성 인식 모델",
            new FileDownloadSpec[] {
                new FileDownloadSpec(
                    "encoder-epoch-99-avg-1.int8.onnx",
                    "https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-korean-2024-06-24/resolve/main/encoder-epoch-99-avg-1.int8.onnx"
                ),
                new FileDownloadSpec(
                    "decoder-epoch-99-avg-1.int8.onnx",
                    "https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-korean-2024-06-24/resolve/main/decoder-epoch-99-avg-1.int8.onnx"
                ),
                new FileDownloadSpec(
                    "joiner-epoch-99-avg-1.int8.onnx",
                    "https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-korean-2024-06-24/resolve/main/joiner-epoch-99-avg-1.int8.onnx"
                ),
                new FileDownloadSpec(
                    "tokens.txt",
                    "https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-korean-2024-06-24/resolve/main/tokens.txt"
                ),
            }
        ));

        m.put(MODEL_STREAMING_ZIPFORMER_KO, new ModelCatalogEntry(
            MODEL_STREAMING_ZIPFORMER_KO,
            "Zipformer 한국어 실시간 스트리밍 인식",
            "stt",
            true,
            "약 78 MB",
            "말하는 도중 부분 인식 결과를 실시간으로 표시하는 한국어 스트리밍 모델",
            new FileDownloadSpec[] {
                new FileDownloadSpec(
                    "encoder-epoch-99-avg-1.int8.onnx",
                    "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/resolve/main/encoder-epoch-99-avg-1.int8.onnx"
                ),
                new FileDownloadSpec(
                    "decoder-epoch-99-avg-1.int8.onnx",
                    "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/resolve/main/decoder-epoch-99-avg-1.int8.onnx"
                ),
                new FileDownloadSpec(
                    "joiner-epoch-99-avg-1.int8.onnx",
                    "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/resolve/main/joiner-epoch-99-avg-1.int8.onnx"
                ),
                new FileDownloadSpec(
                    "tokens.txt",
                    "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/resolve/main/tokens.txt"
                ),
            }
        ));

        m.put(MODEL_QWEN3_ASR, new ModelCatalogEntry(
            MODEL_QWEN3_ASR,
            "Qwen3-ASR 0.6B 고정밀 한국어 인식",
            "stt",
            false,
            "약 520 MB",
            "고정밀 한국어·다국어 온디바이스 음성 인식 모델",
            new FileDownloadSpec[] {
                new FileDownloadSpec(
                    "conv_frontend.onnx",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/conv_frontend.onnx"
                ),
                new FileDownloadSpec(
                    "encoder.int8.onnx",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/encoder.int8.onnx"
                ),
                new FileDownloadSpec(
                    "decoder.int8.onnx",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/decoder.int8.onnx"
                ),
                new FileDownloadSpec(
                    "tokenizer/vocab.json",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/tokenizer/vocab.json"
                ),
                new FileDownloadSpec(
                    "tokenizer/merges.txt",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/tokenizer/merges.txt"
                ),
                new FileDownloadSpec(
                    "tokenizer/tokenizer_config.json",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/tokenizer/tokenizer_config.json"
                ),
            }
        ));

        m.put(MODEL_SENSEVOICE_KO, new ModelCatalogEntry(
            MODEL_SENSEVOICE_KO,
            "SenseVoice 한국어 정상 체크포인트",
            "stt",
            false,
            "약 228 MB",
            "한국어 정상 검증 완료된 2024-07-17 SenseVoice 음성 인식 모델",
            new FileDownloadSpec[] {
                new FileDownloadSpec(
                    "model.int8.onnx",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
                    "https://huggingface.co/chris-cao/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/resolve/main/model.int8.onnx"
                ),
                new FileDownloadSpec(
                    "tokens.txt",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
                    "https://huggingface.co/chris-cao/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/resolve/main/tokens.txt"
                ),
            }
        ));

        m.put(MODEL_SUPERTONIC3_KO, new ModelCatalogEntry(
            MODEL_SUPERTONIC3_KO,
            "Supertonic-3 한국어 온디바이스 음성",
            "tts",
            true,
            "약 145 MB",
            "자연스러운 10종 한국어 화자를 제공하는 초고속 온디바이스 음성 합성 모델",
            new FileDownloadSpec[] {
                new FileDownloadSpec(
                    "duration_predictor.int8.onnx",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/duration_predictor.int8.onnx"
                ),
                new FileDownloadSpec(
                    "text_encoder.int8.onnx",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/text_encoder.int8.onnx"
                ),
                new FileDownloadSpec(
                    "vector_estimator.int8.onnx",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/vector_estimator.int8.onnx"
                ),
                new FileDownloadSpec(
                    "vocoder.int8.onnx",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/vocoder.int8.onnx"
                ),
                new FileDownloadSpec(
                    "voice.bin",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/voice.bin"
                ),
                new FileDownloadSpec(
                    "tts.json",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/tts.json"
                ),
                new FileDownloadSpec(
                    "unicode_indexer.bin",
                    "https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/unicode_indexer.bin"
                ),
            }
        ));

        m.put(MODEL_SILERO_VAD, new ModelCatalogEntry(
            MODEL_SILERO_VAD,
            "Silero VAD 무음 감지기",
            "vad",
            true,
            "약 2 MB",
            "발화 구간만 정확히 추출해 오프라인 음성 인식 정확도를 높이는 경량 VAD",
            new FileDownloadSpec[] {
                new FileDownloadSpec(
                    "silero_vad.onnx",
                    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
                ),
            }
        ));

        return Collections.unmodifiableMap(m);
    }

    private final Context appContext;
    private final Object sttLock = new Object();
    private final Object ttsLock = new Object();
    private final Object ttsInferenceLock = new Object();

    private final AtomicBoolean sttRunning = new AtomicBoolean(false);
    private volatile Thread sttThread = null;
    private volatile AudioRecord activeAudioRecord = null;
    private volatile OnlineRecognizer cachedOnlineRecognizer = null;
    private volatile String cachedOnlineSig = "";
    private volatile OfflineRecognizer cachedOfflineRecognizer = null;
    private volatile String cachedOfflineSig = "";
    private volatile Vad cachedVad = null;
    private volatile String cachedVadSig = "";

    private final AtomicBoolean ttsStopRequested = new AtomicBoolean(false);
    private final AtomicBoolean ttsRunning = new AtomicBoolean(false);
    private final AtomicLong ttsSessionSeq = new AtomicLong(0L);
    private volatile AudioTrack activeAudioTrack = null;
    private volatile OfflineTts cachedSupertonicTts = null;
    private volatile String cachedTtsSig = "";

    public static final String VOICE_MODELS_SUBDIR = "voice_models";
    public static final String ASR_MODELS_SUBDIR = "asr_models";
    private static final String RONA_VAULT_DIR = "rona_vault";

    private final File customVoiceModelsRoot;

    public KoraSherpaVoiceEngine(Context ctx) {
        this(ctx, null);
    }

    public KoraSherpaVoiceEngine(Context ctx, File voiceModelsRoot) {
        this.appContext = ctx.getApplicationContext() != null ? ctx.getApplicationContext() : ctx;
        this.customVoiceModelsRoot = voiceModelsRoot;
    }

    private static void ensureNoMediaSilent(File dir) {
        if (dir == null) return;
        if (!dir.exists()) {
            //noinspection ResultOfMethodCallIgnored
            dir.mkdirs();
        }
        if (!dir.isDirectory()) return;
        File nomedia = new File(dir, ".nomedia");
        try {
            if (!nomedia.exists()) {
                //noinspection ResultOfMethodCallIgnored
                nomedia.createNewFile();
            }
        } catch (Throwable ignored) {
        }
    }

    private static File resolveVaultSubDir(Context ctx, String subDir) {
        if (ctx == null || subDir == null || subDir.trim().isEmpty()) return null;
        File ext = ctx.getExternalFilesDir(null);
        File base = ext != null ? ext : ctx.getFilesDir();
        if (base == null) return null;
        File root = new File(base, RONA_VAULT_DIR);
        ensureNoMediaSilent(root);
        File target = new File(root, subDir);
        ensureNoMediaSilent(target);
        return target;
    }

    public static File getVoiceModelsRoot(Context ctx) {
        return resolveVaultSubDir(ctx, VOICE_MODELS_SUBDIR);
    }

    public File getVoiceModelsRoot() {
        if (customVoiceModelsRoot != null) {
            ensureNoMediaSilent(customVoiceModelsRoot);
            return customVoiceModelsRoot;
        }
        return getVoiceModelsRoot(appContext);
    }

    public static File getModelDir(Context ctx, String modelId) {
        File root = getVoiceModelsRoot(ctx);
        if (root == null) return null;
        if (MODEL_SILERO_VAD.equals(modelId)) {
            return root;
        }
        return new File(root, modelId);
    }

    public static boolean isModelInstalled(Context ctx, String modelId) {
        ModelCatalogEntry entry = CATALOG.get(modelId);
        if (entry == null) return false;
        File dir = getModelDir(ctx, modelId);
        if (dir == null || !dir.isDirectory()) return false;
        for (FileDownloadSpec spec : entry.files) {
            File f = new File(dir, spec.relativePath);
            if (!f.isFile() || f.length() <= 0L) {
                return false;
            }
        }
        return true;
    }

    private static long computeModelSizeBytes(Context ctx, String modelId) {
        ModelCatalogEntry entry = CATALOG.get(modelId);
        if (entry == null) return 0L;
        File dir = getModelDir(ctx, modelId);
        if (dir == null || !dir.isDirectory()) return 0L;
        long total = 0L;
        for (FileDownloadSpec spec : entry.files) {
            File f = new File(dir, spec.relativePath);
            if (f.isFile()) total += f.length();
        }
        return total;
    }

    public JSONObject getStatusJson() {
        JSONObject out = new JSONObject();
        try {
            File root = getVoiceModelsRoot(appContext);
            out.put("ok", true);
            out.put("modelsRoot", root != null ? root.getAbsolutePath() : "");
            out.put("sttRunning", sttRunning.get());
            out.put("ttsRunning", ttsRunning.get());

            boolean zipReady = isModelInstalled(appContext, MODEL_ZIPFORMER_KO);
            boolean streamReady = isModelInstalled(appContext, MODEL_STREAMING_ZIPFORMER_KO);
            boolean qwenReady = isModelInstalled(appContext, MODEL_QWEN3_ASR);
            boolean senseReady = isModelInstalled(appContext, MODEL_SENSEVOICE_KO);
            boolean supertonicReady = isModelInstalled(appContext, MODEL_SUPERTONIC3_KO);
            boolean vadReady = isModelInstalled(appContext, MODEL_SILERO_VAD);

            out.put("sttReady", zipReady || streamReady || qwenReady || senseReady);
            out.put("ttsReady", supertonicReady);
            out.put("vadReady", vadReady);

            String recStt = streamReady
                ? MODEL_STREAMING_ZIPFORMER_KO
                : zipReady
                    ? MODEL_ZIPFORMER_KO
                    : qwenReady
                        ? MODEL_QWEN3_ASR
                        : senseReady
                            ? MODEL_SENSEVOICE_KO
                            : MODEL_ZIPFORMER_KO;
            out.put("recommendedSttModel", recStt);
            out.put("recommendedTtsModel", MODEL_SUPERTONIC3_KO);

            JSONArray models = new JSONArray();
            for (ModelCatalogEntry entry : CATALOG.values()) {
                boolean installed = isModelInstalled(appContext, entry.id);
                JSONObject item = new JSONObject();
                item.put("id", entry.id);
                item.put("name", entry.name);
                item.put("kind", entry.kind);
                item.put("recommended", entry.recommended);
                item.put("sizeHint", entry.sizeHint);
                item.put("description", entry.description);
                item.put("installed", installed);
                item.put("sizeBytes", installed ? computeModelSizeBytes(appContext, entry.id) : 0L);
                models.put(item);
            }
            out.put("models", models);
        } catch (Throwable ignored) {
        }
        return out;
    }

    /**
     * 미디어 자막용 rona_vault/asr_models/sensevoice-small 모델을 한국어가 손상된 2025-09-09 대신
     * 검증된 2024-07-17 체크포인트로 다운로드·복구합니다.
     */
    public static void downloadMediaSenseVoice20240717Model(
        Context ctx,
        AtomicBoolean cancelFlag,
        KoraMediaSubtitleEngine.DownloadProgressCallback cb
    ) throws IOException {
        File asrRoot = resolveVaultSubDir(ctx, ASR_MODELS_SUBDIR);
        if (asrRoot == null) {
            throw new IOException("ASR 모델 저장 폴더를 생성할 수 없습니다.");
        }
        File targetDir = new File(asrRoot, "sensevoice-small");
        ensureNoMediaSilent(targetDir);

        ModelCatalogEntry senseEntry = CATALOG.get(MODEL_SENSEVOICE_KO);
        if (senseEntry == null) {
            throw new IOException("SenseVoice 2024-07-17 모델 메타데이터가 없습니다.");
        }
        downloadSpecsToDirectory(
            "sensevoice-small",
            targetDir,
            senseEntry.files,
            cancelFlag,
            (modelId, phase, percent, downloadedMb, totalMb) -> {
                if (cb != null) {
                    cb.onProgress(phase, percent, downloadedMb, totalMb);
                }
            }
        );
    }

    public static void downloadModel(
        Context ctx,
        String modelId,
        AtomicBoolean cancelFlag,
        DownloadProgressCallback cb
    ) throws IOException {
        ModelCatalogEntry entry = CATALOG.get(modelId);
        if (entry == null) {
            throw new IOException("지원하지 않는 온디바이스 음성 모델 ID입니다: " + modelId);
        }
        File targetDir = getModelDir(ctx, modelId);
        if (targetDir == null) {
            throw new IOException("음성 모델 저장 디렉터리를 생성할 수 없습니다.");
        }
        ensureNoMediaSilent(targetDir);

        // 오프라인 STT 모델 설치 시 Silero VAD가 없으면 함께 받아 정확도 보장
        boolean needsVadToo =
            (MODEL_ZIPFORMER_KO.equals(modelId) || MODEL_QWEN3_ASR.equals(modelId) || MODEL_SENSEVOICE_KO.equals(modelId))
            && !isModelInstalled(ctx, MODEL_SILERO_VAD);

        if (needsVadToo) {
            ModelCatalogEntry vadEntry = CATALOG.get(MODEL_SILERO_VAD);
            if (vadEntry != null) {
                File vadDir = getModelDir(ctx, MODEL_SILERO_VAD);
                if (vadDir != null) {
                    downloadSpecsToDirectory(MODEL_SILERO_VAD, vadDir, vadEntry.files, cancelFlag, cb);
                }
            }
        }

        downloadSpecsToDirectory(modelId, targetDir, entry.files, cancelFlag, cb);
        if (MODEL_SUPERTONIC3_KO.equals(modelId)) {
            try {
                validateSupertonicFilesOrThrow(targetDir);
            } catch (IllegalStateException validationErr) {
                throw new IOException(validationErr.getMessage(), validationErr);
            }
        }
    }

    private static void downloadSpecsToDirectory(
        String modelId,
        File targetDir,
        FileDownloadSpec[] specs,
        AtomicBoolean cancelFlag,
        DownloadProgressCallback cb
    ) throws IOException {
        if (!targetDir.exists()) {
            //noinspection ResultOfMethodCallIgnored
            targetDir.mkdirs();
        }
        int totalFiles = specs.length;
        for (int i = 0; i < totalFiles; i++) {
            if (cancelFlag != null && cancelFlag.get()) {
                throw new IOException("사용자가 다운로드를 취소했습니다.");
            }
            FileDownloadSpec spec = specs[i];
            File dest = new File(targetDir, spec.relativePath);
            File parent = dest.getParentFile();
            if (parent != null && !parent.exists()) {
                //noinspection ResultOfMethodCallIgnored
                parent.mkdirs();
            }
            final int fileIndex = i;
            IOException lastErr = null;
            boolean ok = false;
            for (String url : spec.candidateUrls) {
                if (cancelFlag != null && cancelFlag.get()) {
                    throw new IOException("사용자가 다운로드를 취소했습니다.");
                }
                try {
                    downloadSingleFile(url, dest, cancelFlag, (fileRatio, downloadedBytes, totalBytes) -> {
                        if (cb != null) {
                            double overall = ((double) fileIndex + fileRatio) / (double) Math.max(1, totalFiles);
                            int pct = Math.max(0, Math.min(100, (int) Math.round(overall * 100.0)));
                            cb.onProgress(
                                modelId,
                                "downloading",
                                pct,
                                downloadedBytes / (1024.0 * 1024.0),
                                totalBytes > 0 ? totalBytes / (1024.0 * 1024.0) : 0.0
                            );
                        }
                    });
                    ok = true;
                    break;
                } catch (IOException err) {
                    lastErr = err;
                }
            }
            if (!ok) {
                throw lastErr != null ? lastErr : new IOException("파일 다운로드 실패: " + spec.relativePath);
            }
        }
        if (cb != null) {
            cb.onProgress(modelId, "completed", 100, 0.0, 0.0);
        }
    }

    private interface SingleFileProgress {
        void onByteProgress(double ratio, long downloadedBytes, long totalBytes);
    }

    private static void downloadSingleFile(
        String urlStr,
        File destFile,
        AtomicBoolean cancelFlag,
        SingleFileProgress progress
    ) throws IOException {
        File tmpFile = new File(destFile.getAbsolutePath() + ".part");
        HttpURLConnection conn = null;
        try {
            String currentUrl = urlStr;
            for (int hop = 0; hop <= MAX_HTTP_REDIRECTS; hop++) {
                if (cancelFlag != null && cancelFlag.get()) {
                    throw new IOException("사용자가 다운로드를 취소했습니다.");
                }
                URL url = new URL(currentUrl);
                conn = (HttpURLConnection) url.openConnection();
                conn.setInstanceFollowRedirects(false);
                conn.setConnectTimeout(20_000);
                conn.setReadTimeout(60_000);
                conn.setRequestProperty("User-Agent", "RONA-Android-Voice/1.0");
                int code = conn.getResponseCode();
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                    String location = conn.getHeaderField("Location");
                    conn.disconnect();
                    conn = null;
                    if (location == null || location.trim().isEmpty()) {
                        throw new IOException("리다이렉트 주소가 비어 있습니다: " + destFile.getName());
                    }
                    if (hop == MAX_HTTP_REDIRECTS) {
                        throw new IOException("리다이렉트 허용 횟수를 초과했습니다: " + destFile.getName());
                    }
                    currentUrl = new URL(url, location.trim()).toString();
                    continue;
                }
                if (code < 200 || code >= 300) {
                    throw new IOException("HTTP " + code + " (" + destFile.getName() + ")");
                }
                break;
            }
            if (conn == null) {
                throw new IOException("다운로드 연결을 열지 못했습니다: " + destFile.getName());
            }
            long totalBytes = conn.getContentLengthLong();
            long downloaded = 0L;
            long lastEmitMs = 0L;
            try (InputStream in = new BufferedInputStream(conn.getInputStream(), 65536);
                 OutputStream out = new BufferedOutputStream(new FileOutputStream(tmpFile), 65536)) {
                byte[] buf = new byte[32768];
                int n;
                while ((n = in.read(buf)) >= 0) {
                    if (cancelFlag != null && cancelFlag.get()) {
                        throw new IOException("사용자가 다운로드를 취소했습니다.");
                    }
                    if (n > 0) {
                        out.write(buf, 0, n);
                        downloaded += n;
                        long now = System.currentTimeMillis();
                        if (progress != null && (now - lastEmitMs >= 180L || (totalBytes > 0 && downloaded >= totalBytes))) {
                            lastEmitMs = now;
                            double ratio = totalBytes > 0 ? Math.min(1.0, (double) downloaded / (double) totalBytes) : 0.5;
                            progress.onByteProgress(ratio, downloaded, totalBytes);
                        }
                    }
                }
                out.flush();
            }
            if (downloaded <= 0L || tmpFile.length() <= 0L) {
                throw new IOException("다운로드된 파일이 비어 있습니다: " + destFile.getName());
            }
            if (totalBytes > 0L && downloaded != totalBytes) {
                throw new IOException(
                    "다운로드 크기가 일치하지 않습니다: " + destFile.getName() + " (" + downloaded + "/" + totalBytes + ")"
                );
            }
            if (destFile.exists()) {
                //noinspection ResultOfMethodCallIgnored
                destFile.delete();
            }
            if (!tmpFile.renameTo(destFile)) {
                throw new IOException("다운로드 임시 파일 이동 실패: " + destFile.getName());
            }
        } catch (IOException err) {
            if (tmpFile.exists()) {
                //noinspection ResultOfMethodCallIgnored
                tmpFile.delete();
            }
            throw err;
        } finally {
            if (conn != null) {
                conn.disconnect();
            }
        }
    }

    // ───────────────────── 온디바이스 한국어 STT ─────────────────────

    public String resolveEffectiveSttModel(String requestedModelId) {
        if (requestedModelId != null && !requestedModelId.trim().isEmpty()) {
            String req = requestedModelId.trim();
            if (isModelInstalled(appContext, req)) return req;
        }
        String[] priority = new String[] {
            MODEL_ZIPFORMER_KO,
            MODEL_STREAMING_ZIPFORMER_KO,
            MODEL_QWEN3_ASR,
            MODEL_SENSEVOICE_KO,
        };
        for (String candidate : priority) {
            if (isModelInstalled(appContext, candidate)) return candidate;
        }
        return "";
    }

    public String startSpeechRecognition(String requestedModelId, SpeechListener listener) throws Exception {
        stopSpeechRecognition();
        final String modelId = resolveEffectiveSttModel(requestedModelId);
        if (modelId.isEmpty()) {
            throw new IllegalStateException("설치된 온디바이스 한국어 음성 인식 모델이 없습니다. 먼저 Zipformer 한국어 모델을 설치해 주세요.");
        }

        sttRunning.set(true);
        final Thread worker = new Thread(() -> {
            try {
                if (MODEL_STREAMING_ZIPFORMER_KO.equals(modelId)) {
                    runStreamingZipformerLoop(modelId, listener);
                } else {
                    runOfflineVadSttLoop(modelId, listener);
                }
            } catch (Throwable t) {
                if (listener != null && sttRunning.get()) {
                    listener.onError("SHERPA_STT_ERROR", t.getMessage() != null ? t.getMessage() : t.getClass().getSimpleName());
                }
            } finally {
                sttRunning.set(false);
                releaseAudioRecordSafe();
                if (listener != null) {
                    listener.onCompleted();
                }
            }
        }, "rona-sherpa-stt");
        worker.setDaemon(true);
        sttThread = worker;
        worker.start();
        return modelId;
    }

    public void stopSpeechRecognition() {
        sttRunning.set(false);
        releaseAudioRecordSafe();
        Thread t = sttThread;
        sttThread = null;
        if (t != null && t != Thread.currentThread()) {
            t.interrupt();
            try {
                t.join(1200L);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        }
    }

    private void releaseAudioRecordSafe() {
        AudioRecord rec = activeAudioRecord;
        activeAudioRecord = null;
        if (rec != null) {
            try {
                if (rec.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                    rec.stop();
                }
            } catch (Throwable ignored) {
            }
            try {
                rec.release();
            } catch (Throwable ignored) {
            }
        }
    }

    @SuppressLint("MissingPermission")
    private AudioRecord openMicRecorder() {
        int minBuf = AudioRecord.getMinBufferSize(
            STT_SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        );
        int bufSize = Math.max(minBuf * 2, STT_SAMPLE_RATE * 2);
        AudioRecord rec = new AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            STT_SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufSize
        );
        if (rec.getState() != AudioRecord.STATE_INITIALIZED) {
            rec.release();
            rec = new AudioRecord(
                MediaRecorder.AudioSource.MIC,
                STT_SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufSize
            );
        }
        if (rec.getState() != AudioRecord.STATE_INITIALIZED) {
            rec.release();
            throw new IllegalStateException("안드로이드 마이크(AudioRecord) 초기화에 실패했습니다.");
        }
        activeAudioRecord = rec;
        rec.startRecording();
        return rec;
    }

    private OnlineRecognizer getOrCreateOnlineRecognizer(String modelId) {
        synchronized (sttLock) {
            File dir = getModelDir(appContext, modelId);
            String sig = modelId + "@" + (dir != null ? dir.getAbsolutePath() : "");
            if (cachedOnlineRecognizer != null && sig.equals(cachedOnlineSig)) {
                return cachedOnlineRecognizer;
            }
            if (cachedOnlineRecognizer != null) {
                try {
                    cachedOnlineRecognizer.release();
                } catch (Throwable ignored) {
                }
                cachedOnlineRecognizer = null;
            }
            if (dir == null) {
                throw new IllegalStateException("스트리밍 음성 모델 경로를 찾을 수 없습니다.");
            }
            OnlineTransducerModelConfig tc = new OnlineTransducerModelConfig();
            tc.setEncoder(new File(dir, "encoder-epoch-99-avg-1.int8.onnx").getAbsolutePath());
            tc.setDecoder(new File(dir, "decoder-epoch-99-avg-1.int8.onnx").getAbsolutePath());
            tc.setJoiner(new File(dir, "joiner-epoch-99-avg-1.int8.onnx").getAbsolutePath());

            OnlineModelConfig mc = new OnlineModelConfig();
            mc.setTransducer(tc);
            mc.setTokens(new File(dir, "tokens.txt").getAbsolutePath());
            mc.setNumThreads(4);
            mc.setProvider("cpu");
            mc.setModelType("zipformer2");

            FeatureConfig fc = new FeatureConfig();
            fc.setSampleRate(STT_SAMPLE_RATE);
            fc.setFeatureDim(80);

            EndpointConfig ec = new EndpointConfig();
            ec.setRule1(new EndpointRule(false, 2.4f, 0.0f));
            ec.setRule2(new EndpointRule(true, 1.0f, 0.0f));
            ec.setRule3(new EndpointRule(false, 0.0f, 20.0f));

            OnlineRecognizerConfig cfg = new OnlineRecognizerConfig();
            cfg.setFeatConfig(fc);
            cfg.setModelConfig(mc);
            cfg.setEndpointConfig(ec);
            cfg.setEnableEndpoint(true);
            cfg.setDecodingMethod("greedy_search");

            cachedOnlineRecognizer = new OnlineRecognizer(null, cfg);
            cachedOnlineSig = sig;
            return cachedOnlineRecognizer;
        }
    }

    private OfflineRecognizer getOrCreateOfflineRecognizer(String modelId) {
        synchronized (sttLock) {
            File dir = getModelDir(appContext, modelId);
            String sig = modelId + "@" + (dir != null ? dir.getAbsolutePath() : "");
            if (cachedOfflineRecognizer != null && sig.equals(cachedOfflineSig)) {
                return cachedOfflineRecognizer;
            }
            if (cachedOfflineRecognizer != null) {
                try {
                    cachedOfflineRecognizer.release();
                } catch (Throwable ignored) {
                }
                cachedOfflineRecognizer = null;
            }
            if (dir == null) {
                throw new IllegalStateException("오프라인 음성 모델 경로를 찾을 수 없습니다.");
            }

            OfflineModelConfig mc = new OfflineModelConfig();
            mc.setNumThreads(4);
            mc.setProvider("cpu");

            if (MODEL_ZIPFORMER_KO.equals(modelId)) {
                OfflineTransducerModelConfig tc = new OfflineTransducerModelConfig();
                tc.setEncoder(new File(dir, "encoder-epoch-99-avg-1.int8.onnx").getAbsolutePath());
                tc.setDecoder(new File(dir, "decoder-epoch-99-avg-1.int8.onnx").getAbsolutePath());
                tc.setJoiner(new File(dir, "joiner-epoch-99-avg-1.int8.onnx").getAbsolutePath());
                mc.setTransducer(tc);
                mc.setTokens(new File(dir, "tokens.txt").getAbsolutePath());
            } else if (MODEL_QWEN3_ASR.equals(modelId)) {
                OfflineQwen3AsrModelConfig qc = new OfflineQwen3AsrModelConfig();
                qc.setConvFrontend(new File(dir, "conv_frontend.onnx").getAbsolutePath());
                qc.setEncoder(new File(dir, "encoder.int8.onnx").getAbsolutePath());
                qc.setDecoder(new File(dir, "decoder.int8.onnx").getAbsolutePath());
                qc.setTokenizer(new File(dir, "tokenizer").getAbsolutePath());
                mc.setQwen3Asr(qc);
            } else if (MODEL_SENSEVOICE_KO.equals(modelId)) {
                OfflineSenseVoiceModelConfig sc = new OfflineSenseVoiceModelConfig();
                sc.setModel(new File(dir, "model.int8.onnx").getAbsolutePath());
                sc.setLanguage("ko");
                sc.setUseInverseTextNormalization(true);
                mc.setSenseVoice(sc);
                mc.setTokens(new File(dir, "tokens.txt").getAbsolutePath());
            } else {
                throw new IllegalArgumentException("지원하지 않는 오프라인 음성 모델입니다: " + modelId);
            }

            FeatureConfig fc = new FeatureConfig();
            fc.setSampleRate(STT_SAMPLE_RATE);
            fc.setFeatureDim(80);

            OfflineRecognizerConfig cfg = new OfflineRecognizerConfig();
            cfg.setFeatConfig(fc);
            cfg.setModelConfig(mc);
            cfg.setDecodingMethod("greedy_search");

            cachedOfflineRecognizer = new OfflineRecognizer(null, cfg);
            cachedOfflineSig = sig;
            return cachedOfflineRecognizer;
        }
    }

    private Vad getOrCreateSileroVad() {
        synchronized (sttLock) {
            if (!isModelInstalled(appContext, MODEL_SILERO_VAD)) return null;
            File root = getVoiceModelsRoot(appContext);
            if (root == null) return null;
            File vadFile = new File(root, MODEL_SILERO_VAD);
            String sig = vadFile.getAbsolutePath();
            if (cachedVad != null && sig.equals(cachedVadSig)) {
                cachedVad.reset();
                return cachedVad;
            }
            if (cachedVad != null) {
                try {
                    cachedVad.release();
                } catch (Throwable ignored) {
                }
                cachedVad = null;
            }
            SileroVadModelConfig svc = new SileroVadModelConfig();
            svc.setModel(vadFile.getAbsolutePath());
            svc.setThreshold(0.45f);
            svc.setMinSilenceDuration(0.45f);
            svc.setMinSpeechDuration(0.25f);
            svc.setWindowSize(VAD_WINDOW_SAMPLES);
            svc.setMaxSpeechDuration(15.0f);

            VadModelConfig vmc = new VadModelConfig();
            vmc.setSileroVadModelConfig(svc);
            vmc.setSampleRate(STT_SAMPLE_RATE);
            vmc.setNumThreads(1);
            vmc.setProvider("cpu");

            cachedVad = new Vad(null, vmc);
            cachedVadSig = sig;
            return cachedVad;
        }
    }

    private void runStreamingZipformerLoop(String modelId, SpeechListener listener) {
        OnlineRecognizer recognizer = getOrCreateOnlineRecognizer(modelId);
        AudioRecord recorder = openMicRecorder();
        OnlineStream stream = recognizer.createStream("");
        short[] pcm = new short[1600]; // 100ms
        String lastPartial = "";
        try {
            while (sttRunning.get()) {
                int read = recorder.read(pcm, 0, pcm.length);
                if (read <= 0) continue;
                float[] samples = pcm16ToFloat(pcm, read);
                emitAudioLevel(samples, listener);

                stream.acceptWaveform(samples, STT_SAMPLE_RATE);
                while (recognizer.isReady(stream)) {
                    recognizer.decode(stream);
                }
                OnlineRecognizerResult res = recognizer.getResult(stream);
                String text = cleanKoreanTranscript(res != null ? res.getText() : "");
                if (!text.isEmpty() && !text.equals(lastPartial)) {
                    lastPartial = text;
                    if (listener != null) listener.onPartial(text);
                }
                if (recognizer.isEndpoint(stream)) {
                    if (!text.isEmpty() && listener != null) {
                        listener.onFinal(text);
                    }
                    lastPartial = "";
                    recognizer.reset(stream);
                }
            }
            // 정지 시 남은 버퍼 플러시
            stream.inputFinished();
            while (recognizer.isReady(stream)) {
                recognizer.decode(stream);
            }
            OnlineRecognizerResult tail = recognizer.getResult(stream);
            String finalText = cleanKoreanTranscript(tail != null ? tail.getText() : "");
            if (!finalText.isEmpty() && listener != null) {
                listener.onFinal(finalText);
            }
        } finally {
            try {
                stream.release();
            } catch (Throwable ignored) {
            }
        }
    }

    private void runOfflineVadSttLoop(String modelId, SpeechListener listener) {
        OfflineRecognizer recognizer = getOrCreateOfflineRecognizer(modelId);
        Vad vad = getOrCreateSileroVad();
        AudioRecord recorder = openMicRecorder();
        short[] pcm = new short[VAD_WINDOW_SAMPLES]; // 32ms @ 16kHz
        List<Float> fallbackBuffer = new ArrayList<>();
        int silenceFrames = 0;
        boolean speechActive = false;

        while (sttRunning.get()) {
            int read = recorder.read(pcm, 0, pcm.length);
            if (read <= 0) continue;
            float[] chunk = pcm16ToFloat(pcm, read);
            emitAudioLevel(chunk, listener);

            if (vad != null) {
                vad.acceptWaveform(chunk);
                while (!vad.empty()) {
                    SpeechSegment seg = vad.front();
                    vad.pop();
                    if (seg != null && seg.getSamples() != null && seg.getSamples().length >= 3200) {
                        String text = decodeOfflineSamples(recognizer, seg.getSamples());
                        if (!text.isEmpty() && listener != null) {
                            listener.onFinal(text);
                        }
                    }
                }
            } else {
                // Silero VAD 미설치 시 에너지 기반 구간 분리 폴백
                double rms = computeRms(chunk);
                if (rms >= 0.015) {
                    speechActive = true;
                    silenceFrames = 0;
                    for (float v : chunk) fallbackBuffer.add(v);
                } else if (speechActive) {
                    for (float v : chunk) fallbackBuffer.add(v);
                    silenceFrames += 1;
                    if (silenceFrames >= 18 || fallbackBuffer.size() >= STT_SAMPLE_RATE * 15) {
                        float[] arr = toFloatArray(fallbackBuffer);
                        fallbackBuffer.clear();
                        speechActive = false;
                        silenceFrames = 0;
                        if (arr.length >= 4000) {
                            String text = decodeOfflineSamples(recognizer, arr);
                            if (!text.isEmpty() && listener != null) {
                                listener.onFinal(text);
                            }
                        }
                    }
                }
            }
        }

        // 정지 시 남은 발화 구간 처리
        if (vad != null) {
            vad.flush();
            while (!vad.empty()) {
                SpeechSegment seg = vad.front();
                vad.pop();
                if (seg != null && seg.getSamples() != null && seg.getSamples().length >= 2400) {
                    String text = decodeOfflineSamples(recognizer, seg.getSamples());
                    if (!text.isEmpty() && listener != null) {
                        listener.onFinal(text);
                    }
                }
            }
        } else if (fallbackBuffer.size() >= 3200) {
            String text = decodeOfflineSamples(recognizer, toFloatArray(fallbackBuffer));
            if (!text.isEmpty() && listener != null) {
                listener.onFinal(text);
            }
        }
    }

    private String decodeOfflineSamples(OfflineRecognizer recognizer, float[] samples) {
        OfflineStream stream = recognizer.createStream();
        try {
            stream.acceptWaveform(samples, STT_SAMPLE_RATE);
            recognizer.decode(stream);
            OfflineRecognizerResult result = recognizer.getResult(stream);
            return cleanKoreanTranscript(result != null ? result.getText() : "");
        } finally {
            try {
                stream.release();
            } catch (Throwable ignored) {
            }
        }
    }

    // ───────────────────── 온디바이스 한국어 TTS (Supertonic-3) ─────────────────────

    private static void deleteCorruptedFileAndThrow(File file, String reason) {
        if (file != null && file.exists()) {
            //noinspection ResultOfMethodCallIgnored
            file.delete();
        }
        throw new IllegalStateException(reason);
    }

    private static String readUtf8File(File file) throws IOException {
        try (InputStream in = new BufferedInputStream(new FileInputStream(file));
             ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) >= 0) {
                if (n > 0) out.write(buf, 0, n);
            }
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    static void validateSupertonicFilesOrThrow(File dir) {
        if (dir == null || !dir.isDirectory()) {
            throw new IllegalStateException("Supertonic-3 모델 폴더를 찾을 수 없습니다. 음성 모델을 다시 설치해 주세요.");
        }

        // 1) tts.json (>= 256B, UTF-8 JSON with "ae" and "ttl")
        File ttsJson = new File(dir, "tts.json");
        if (!ttsJson.isFile() || ttsJson.length() < 256L) {
            deleteCorruptedFileAndThrow(
                ttsJson,
                "Supertonic-3 설정 파일이 손상되었거나 불완전해 정리했습니다. 음성 모델을 다시 설치해 주세요."
            );
        }
        try {
            JSONObject obj = new JSONObject(readUtf8File(ttsJson));
            if (!obj.has("ae") || obj.isNull("ae") || !obj.has("ttl") || obj.isNull("ttl")) {
                deleteCorruptedFileAndThrow(
                    ttsJson,
                    "Supertonic-3 설정 파일 구조가 올바르지 않아 정리했습니다. 음성 모델을 다시 설치해 주세요."
                );
            }
        } catch (IllegalStateException ise) {
            throw ise;
        } catch (Throwable t) {
            deleteCorruptedFileAndThrow(
                ttsJson,
                "Supertonic-3 설정 파일을 읽을 수 없어 정리했습니다. 음성 모델을 다시 설치해 주세요."
            );
        }

        // 2) unicode_indexer.bin (>= 65536B && length % 4 == 0)
        File indexer = new File(dir, "unicode_indexer.bin");
        long indexerLen = indexer.isFile() ? indexer.length() : -1L;
        if (indexerLen < 65536L || (indexerLen % 4L) != 0L) {
            deleteCorruptedFileAndThrow(
                indexer,
                "Supertonic-3 문자 인덱스 파일이 손상되어 정리했습니다. 음성 모델을 다시 설치해 주세요."
            );
        }

        // 3) voice.bin (>= 48B, 6 little-endian int64 dims d0..d5 > 0, 48 + (d0*d1*d2 + d3*d4*d5)*4 == fileLength)
        File voiceBin = new File(dir, "voice.bin");
        long voiceLen = voiceBin.isFile() ? voiceBin.length() : -1L;
        if (voiceLen < 48L) {
            deleteCorruptedFileAndThrow(
                voiceBin,
                "Supertonic-3 화자 스타일 파일이 손상되어 정리했습니다. 음성 모델을 다시 설치해 주세요."
            );
        }
        try (InputStream in = new FileInputStream(voiceBin)) {
            byte[] header = new byte[48];
            int offset = 0;
            while (offset < header.length) {
                int r = in.read(header, offset, header.length - offset);
                if (r < 0) break;
                offset += r;
            }
            if (offset < 48) {
                deleteCorruptedFileAndThrow(
                    voiceBin,
                    "Supertonic-3 화자 스타일 헤더가 손상되어 정리했습니다. 음성 모델을 다시 설치해 주세요."
                );
            }
            ByteBuffer bb = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN);
            long d0 = bb.getLong();
            long d1 = bb.getLong();
            long d2 = bb.getLong();
            long d3 = bb.getLong();
            long d4 = bb.getLong();
            long d5 = bb.getLong();
            if (d0 <= 0L || d1 <= 0L || d2 <= 0L || d3 <= 0L || d4 <= 0L || d5 <= 0L) {
                deleteCorruptedFileAndThrow(
                    voiceBin,
                    "Supertonic-3 화자 스타일 차원 정보가 손상되어 정리했습니다. 음성 모델을 다시 설치해 주세요."
                );
            }
            long partA = Math.multiplyExact(Math.multiplyExact(d0, d1), d2);
            long partB = Math.multiplyExact(Math.multiplyExact(d3, d4), d5);
            long totalFloats = Math.addExact(partA, partB);
            long expectedBytes = Math.addExact(48L, Math.multiplyExact(totalFloats, 4L));
            if (expectedBytes != voiceLen) {
                deleteCorruptedFileAndThrow(
                    voiceBin,
                    "Supertonic-3 화자 스타일 파일 크기가 일치하지 않아 정리했습니다. 음성 모델을 다시 설치해 주세요."
                );
            }
        } catch (IllegalStateException ise) {
            throw ise;
        } catch (Throwable t) {
            deleteCorruptedFileAndThrow(
                voiceBin,
                "Supertonic-3 화자 스타일 파일 검증에 실패해 정리했습니다. 음성 모델을 다시 설치해 주세요."
            );
        }

        // 4) 4 ONNX model files (each >= 65536B)
        String[] onnxNames = new String[] {
            "duration_predictor.int8.onnx",
            "text_encoder.int8.onnx",
            "vector_estimator.int8.onnx",
            "vocoder.int8.onnx",
        };
        for (String name : onnxNames) {
            File onnxFile = new File(dir, name);
            if (!onnxFile.isFile() || onnxFile.length() < 65536L) {
                deleteCorruptedFileAndThrow(
                    onnxFile,
                    "Supertonic-3 모델 파일(" + name + ")이 손상되어 정리했습니다. 음성 모델을 다시 설치해 주세요."
                );
            }
        }
    }

    static List<String> splitKoreanTtsSubChunks(String text, int maxChars) {
        List<String> result = new ArrayList<>();
        if (text == null) return result;
        String clean = text.trim();
        if (clean.isEmpty()) return result;
        int limit = Math.max(24, maxChars);

        List<String> sentences = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        int len = clean.length();
        for (int i = 0; i < len; i++) {
            char ch = clean.charAt(i);
            if (ch == '\r') continue;
            if (ch == '\n') {
                String seg = cur.toString().trim();
                if (!seg.isEmpty()) sentences.add(seg);
                cur.setLength(0);
                continue;
            }
            cur.append(ch);
            boolean isTerminal = (ch == '.' || ch == '!' || ch == '?' || ch == '~' || ch == '…');
            if (isTerminal) {
                // 소수점(3.5%, 1.2만)은 문장 경계로 자르지 않음
                if (ch == '.' && i + 1 < len && Character.isDigit(clean.charAt(i + 1))) {
                    continue;
                }
                // 연속 문장부호(... !? 등)는 함께 묶음
                while (i + 1 < len) {
                    char next = clean.charAt(i + 1);
                    if (next == '.' || next == '!' || next == '?' || next == '~' || next == '…'
                        || next == '"' || next == '\'' || next == '”' || next == '’' || next == ')' || next == ']') {
                        cur.append(next);
                        i += 1;
                    } else {
                        break;
                    }
                }
                String seg = cur.toString().trim();
                if (!seg.isEmpty()) sentences.add(seg);
                cur.setLength(0);
            }
        }
        String tail = cur.toString().trim();
        if (!tail.isEmpty()) sentences.add(tail);

        for (String sentence : sentences) {
            String rest = sentence.trim();
            while (rest.length() > limit) {
                int cut = -1;
                int minCut = Math.max(12, limit / 2);
                for (int j = Math.min(limit, rest.length() - 1); j >= minCut; j--) {
                    char c = rest.charAt(j);
                    if (c == ',' || c == ';' || c == ':' || c == '·') {
                        cut = j + 1;
                        break;
                    }
                }
                if (cut < 0) {
                    for (int j = Math.min(limit, rest.length() - 1); j >= minCut; j--) {
                        if (Character.isWhitespace(rest.charAt(j))) {
                            cut = j;
                            break;
                        }
                    }
                }
                if (cut <= 0) {
                    cut = limit;
                }
                String head = rest.substring(0, cut).trim();
                if (!head.isEmpty()) result.add(head);
                rest = rest.substring(cut).trim();
            }
            if (!rest.isEmpty()) {
                result.add(rest);
            }
        }
        return result;
    }

    private OfflineTts getOrCreateSupertonicTts() {
        synchronized (ttsLock) {
            if (!isModelInstalled(appContext, MODEL_SUPERTONIC3_KO)) {
                throw new IllegalStateException("Supertonic-3 한국어 음성 모델이 설치되지 않았습니다.");
            }
            File dir = getModelDir(appContext, MODEL_SUPERTONIC3_KO);
            String sig = dir != null ? dir.getAbsolutePath() : "";
            if (cachedSupertonicTts != null && sig.equals(cachedTtsSig)) {
                return cachedSupertonicTts;
            }
            if (cachedSupertonicTts != null) {
                try {
                    cachedSupertonicTts.release();
                } catch (Throwable ignored) {
                }
                cachedSupertonicTts = null;
            }
            validateSupertonicFilesOrThrow(dir);

            OfflineTtsSupertonicModelConfig st = new OfflineTtsSupertonicModelConfig();
            st.setDurationPredictor(new File(dir, "duration_predictor.int8.onnx").getAbsolutePath());
            st.setTextEncoder(new File(dir, "text_encoder.int8.onnx").getAbsolutePath());
            st.setVectorEstimator(new File(dir, "vector_estimator.int8.onnx").getAbsolutePath());
            st.setVocoder(new File(dir, "vocoder.int8.onnx").getAbsolutePath());
            st.setTtsJson(new File(dir, "tts.json").getAbsolutePath());
            st.setUnicodeIndexer(new File(dir, "unicode_indexer.bin").getAbsolutePath());
            st.setVoiceStyle(new File(dir, "voice.bin").getAbsolutePath());

            OfflineTtsModelConfig mc = new OfflineTtsModelConfig();
            mc.setSupertonic(st);
            mc.setNumThreads(4);
            mc.setProvider("cpu");

            OfflineTtsConfig cfg = new OfflineTtsConfig();
            cfg.setModel(mc);

            cachedSupertonicTts = new OfflineTts(null, cfg);
            cachedTtsSig = sig;
            return cachedSupertonicTts;
        }
    }

    public void synthesizeAndPlaySupertonic(
        String rawText,
        int speakerId,
        int numSteps,
        float speed,
        String lang,
        TtsListener listener
    ) {
        final long mySeq = ttsSessionSeq.incrementAndGet();
        ttsStopRequested.set(true);
        releaseAudioTrackSafe();

        final String text = rawText != null ? Normalizer.normalize(rawText.trim(), Normalizer.Form.NFC) : "";
        if (text.isEmpty()) {
            if (listener != null) listener.onError("EMPTY_TEXT", "합성할 텍스트가 비어 있습니다.");
            return;
        }
        final List<String> subChunks = splitKoreanTtsSubChunks(text, TTS_SUBCHUNK_MAX_CHARS);
        if (subChunks.isEmpty()) {
            if (listener != null) listener.onError("EMPTY_TEXT", "합성할 텍스트가 비어 있습니다.");
            return;
        }

        final int clampedSid = Math.max(0, Math.min(9, speakerId));
        final int clampedSteps = Math.max(4, Math.min(12, numSteps));
        final float clampedSpeed = Math.max(0.5f, Math.min(2.0f, speed > 0f ? speed : 1.0f));
        final String effectiveLang = (lang == null || lang.trim().isEmpty()) ? "ko" : lang.trim().toLowerCase(Locale.ROOT);

        synchronized (ttsInferenceLock) {
            if (ttsSessionSeq.get() != mySeq) {
                if (listener != null) listener.onStopped();
                return;
            }
            ttsStopRequested.set(false);
            ttsRunning.set(true);

            AudioTrack track = null;
            try {
                OfflineTts tts = getOrCreateSupertonicTts();
                if (ttsStopRequested.get() || ttsSessionSeq.get() != mySeq) {
                    if (listener != null) listener.onStopped();
                    return;
                }

                int sampleRate = tts.sampleRate() > 0 ? tts.sampleRate() : TTS_DEFAULT_SAMPLE_RATE;
                int minBuf = AudioTrack.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_OUT_MONO,
                    AudioFormat.ENCODING_PCM_16BIT
                );
                if (minBuf <= 0) {
                    minBuf = sampleRate * 2;
                }
                int bufferSizeBytes = Math.max(minBuf * 2, sampleRate * 2);

                track = new AudioTrack.Builder()
                    .setAudioAttributes(
                        new AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build()
                    )
                    .setAudioFormat(
                        new AudioFormat.Builder()
                            .setSampleRate(sampleRate)
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(bufferSizeBytes)
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .build();

                if (track.getState() != AudioTrack.STATE_INITIALIZED) {
                    throw new IllegalStateException("안드로이드 오디오 출력 초기화에 실패했습니다.");
                }

                activeAudioTrack = track;
                track.play();
                if (listener != null) listener.onStarted(sampleRate);

                GenerationConfig gen = new GenerationConfig();
                gen.setSid(clampedSid);
                gen.setNumSteps(clampedSteps);
                gen.setSpeed(clampedSpeed);
                gen.setExtra(Collections.singletonMap("lang", effectiveLang));

                int chunkCounter = 0;
                long totalFramesWritten = 0L;

                for (String subChunk : subChunks) {
                    if (ttsStopRequested.get() || ttsSessionSeq.get() != mySeq) {
                        break;
                    }
                    GeneratedAudio audio = tts.generateWithConfig(subChunk, gen);
                    if (ttsStopRequested.get() || ttsSessionSeq.get() != mySeq) {
                        break;
                    }
                    float[] samples = audio != null ? audio.getSamples() : null;
                    if (samples != null && samples.length > 0) {
                        int written = writeFloatSamplesAsPcm16(track, samples, mySeq);
                        chunkCounter += 1;
                        totalFramesWritten += written;
                        if (listener != null && !ttsStopRequested.get() && ttsSessionSeq.get() == mySeq) {
                            listener.onProgress(chunkCounter, (int) Math.min(Integer.MAX_VALUE, totalFramesWritten));
                        }
                    }
                }

                if (ttsStopRequested.get() || ttsSessionSeq.get() != mySeq) {
                    if (listener != null) listener.onStopped();
                } else {
                    waitForAudioTrackDrain(track, totalFramesWritten, sampleRate, mySeq);
                    if (ttsStopRequested.get() || ttsSessionSeq.get() != mySeq) {
                        if (listener != null) listener.onStopped();
                    } else if (listener != null) {
                        listener.onCompleted();
                    }
                }
            } catch (Throwable t) {
                if (ttsStopRequested.get() || ttsSessionSeq.get() != mySeq) {
                    if (listener != null) listener.onStopped();
                } else if (listener != null) {
                    listener.onError(
                        "SHERPA_TTS_ERROR",
                        t.getMessage() != null ? t.getMessage() : t.getClass().getSimpleName()
                    );
                }
            } finally {
                ttsRunning.set(false);
                if (track != null && activeAudioTrack == track) {
                    releaseAudioTrackSafe();
                } else if (track != null) {
                    try {
                        track.release();
                    } catch (Throwable ignored) {
                    }
                }
            }
        }
    }

    private int writeFloatSamplesAsPcm16(AudioTrack track, float[] samples, long mySeq) {
        if (samples == null || samples.length == 0) return 0;
        short[] pcm16 = new short[samples.length];
        for (int i = 0; i < samples.length; i++) {
            float v = samples[i];
            if (!Float.isFinite(v)) {
                pcm16[i] = 0;
            } else {
                float clamped = Math.max(-1.0f, Math.min(1.0f, v));
                int quantized = Math.round(clamped * 32767.0f);
                pcm16[i] = (short) Math.max(-32768, Math.min(32767, quantized));
            }
        }
        int offset = 0;
        while (offset < pcm16.length && !ttsStopRequested.get() && ttsSessionSeq.get() == mySeq) {
            int written = track.write(pcm16, offset, pcm16.length - offset, AudioTrack.WRITE_BLOCKING);
            if (written <= 0) break;
            offset += written;
        }
        return offset;
    }

    private void waitForAudioTrackDrain(AudioTrack track, long totalFramesWritten, int sampleRate, long mySeq) {
        if (track == null || totalFramesWritten <= 0L || sampleRate <= 0) return;
        try {
            long initialHead = track.getPlaybackHeadPosition() & 0xFFFFFFFFL;
            long remainingAtEnd = Math.max(0L, totalFramesWritten - initialHead);
            long maxWaitMs = Math.min(5000L, Math.max(250L, (remainingAtEnd * 1000L / sampleRate) + 450L));
            long deadlineMs = System.currentTimeMillis() + maxWaitMs;
            long lastHead = -1L;
            long stagnantSince = 0L;
            while (!ttsStopRequested.get() && ttsSessionSeq.get() == mySeq) {
                long head = track.getPlaybackHeadPosition() & 0xFFFFFFFFL;
                if (head >= totalFramesWritten) break;
                long now = System.currentTimeMillis();
                if (now >= deadlineMs) break;
                if (head == lastHead) {
                    if (stagnantSince == 0L) stagnantSince = now;
                    else if (now - stagnantSince >= 350L) break;
                } else {
                    lastHead = head;
                    stagnantSince = 0L;
                }
                long remFrames = totalFramesWritten - head;
                long sleepMs = Math.max(15L, Math.min(50L, (remFrames * 1000L) / sampleRate));
                try {
                    Thread.sleep(sleepMs);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    break;
                }
            }
        } catch (Throwable ignored) {
        }
    }

    public void stopTts() {
        ttsSessionSeq.incrementAndGet();
        ttsStopRequested.set(true);
        releaseAudioTrackSafe();
    }

    private void releaseAudioTrackSafe() {
        AudioTrack track = activeAudioTrack;
        activeAudioTrack = null;
        if (track != null) {
            try {
                if (track.getPlayState() == AudioTrack.PLAYSTATE_PLAYING) {
                    track.pause();
                    track.flush();
                    track.stop();
                }
            } catch (Throwable ignored) {
            }
            try {
                track.release();
            } catch (Throwable ignored) {
            }
        }
    }

    public void releaseAll() {
        stopSpeechRecognition();
        stopTts();
        synchronized (sttLock) {
            if (cachedOnlineRecognizer != null) {
                try { cachedOnlineRecognizer.release(); } catch (Throwable ignored) {}
                cachedOnlineRecognizer = null;
                cachedOnlineSig = "";
            }
            if (cachedOfflineRecognizer != null) {
                try { cachedOfflineRecognizer.release(); } catch (Throwable ignored) {}
                cachedOfflineRecognizer = null;
                cachedOfflineSig = "";
            }
            if (cachedVad != null) {
                try { cachedVad.release(); } catch (Throwable ignored) {}
                cachedVad = null;
                cachedVadSig = "";
            }
        }
        synchronized (ttsInferenceLock) {
            synchronized (ttsLock) {
                if (cachedSupertonicTts != null) {
                    try { cachedSupertonicTts.release(); } catch (Throwable ignored) {}
                    cachedSupertonicTts = null;
                    cachedTtsSig = "";
                }
            }
        }
    }

    // ───────────────────── 오디오/텍스트 유틸리티 ─────────────────────

    private static float[] pcm16ToFloat(short[] pcm, int len) {
        float[] out = new float[len];
        for (int i = 0; i < len; i++) {
            out[i] = pcm[i] / 32768.0f;
        }
        return out;
    }

    private static double computeRms(float[] samples) {
        if (samples == null || samples.length == 0) return 0.0;
        double sum = 0.0;
        for (float s : samples) sum += (double) s * (double) s;
        return Math.sqrt(sum / (double) samples.length);
    }

    private static void emitAudioLevel(float[] samples, SpeechListener listener) {
        if (listener == null) return;
        double rms = computeRms(samples);
        int level = (int) Math.max(0, Math.min(100, Math.round(rms * 320.0)));
        listener.onAudioLevel(level);
    }

    private static float[] toFloatArray(List<Float> list) {
        float[] out = new float[list.size()];
        for (int i = 0; i < list.size(); i++) {
            out[i] = list.get(i);
        }
        return out;
    }

    public static String cleanKoreanTranscript(String raw) {
        if (raw == null) return "";
        String normalized = Normalizer.normalize(raw, Normalizer.Form.NFC);
        String cleaned = SENSEVOICE_TAG_PATTERN.matcher(normalized).replaceAll(" ").replaceAll("\\s+", " ").trim();
        if (cleaned.isEmpty()) return "";
        String core = cleaned.replaceAll("^[\"'“”‘’(\\[\\s]+|[\"'“”‘’)\\]\\s.!?,~…]+$", "").trim();
        for (Pattern p : KOREAN_HALLUCINATION_PATTERNS) {
            if (p.matcher(core).matches()) {
                return "";
            }
        }
        return cleaned;
    }
}
