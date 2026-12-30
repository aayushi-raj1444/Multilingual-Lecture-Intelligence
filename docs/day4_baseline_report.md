# Day 4: Baseline Benchmark & Whisper Failure Modes (Raw Audio)

**Model:** `faster-whisper` (`small`, `cpu`, `int8`, `language=None`, `vad_filter=True`)  
**Dataset:** 20 raw clips (10 clean `en`, 5 noisy overlapped `en`, 5 clean `hi` with English ECE terms)

## 1. Per-Language & Noise-Level Summary
| Category | Samples | Avg WER (%) | Avg CER (%) |
| :--- | :---: | :---: | :---: |
| English (`en`) | 15 | 1.31% | 0.88% |
| Hindi (`hi`) | 5 | 81.64% | 54.70% |
| Clean (all) | 15 | 27.98% | 18.60% |
| Noisy (all) | 5 | 1.63% | 1.54% |
| **Overall** | **20** | **21.39%** | **14.33%** |

*Note: The `clean` average (27.98% WER) is pulled up entirely by the 5 Hindi clips (81.64% avg WER); the 10 clean English clips average 1.15% WER.*

## 2. Documented Whisper Failure Modes
| Clip ID | WER / CER | Failure Type | Reference Snippet | Whisper Output Snippet | Whisper Signals |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `sample_4` | 100.00% / 89.78% | **Script mismatch + garbage Unicode tokens** (detected `hi` but emitted Latin English + corrupted characters `ौlement`, `ौữngs`) | `बाइनरी फेज शिफ्ट कीं, या क्वाड्रैचर फेज़ शिफ्ट कीं...` | `ौlement primary phase shift keying or quadrature phase shifting... ौữngs performance...` | `lang=hi (0.9668)`, `logprob=-2.511`, `no_speech=0.057`, `comp=1.274` |
| `sample_3` | 93.10% / 82.10% | **Dropped speech + hybrid-script corruption** (dropped opening clause; mixed Devanagari+Latin in `सिmpel rate`; phonetic errors `माध्यम` → `मादेम`) | `होता है, उसपे क्या इम्पैक्ट क्या पड़ता है, उसका हम बेसिकली बिट रेट निकालेंगे, सिंबल रेट निकालेंगे...` | `सिmpel rate, different modulation schemes के मादेम से से, मैं बाद करो।` | `lang=hi (0.9863)`, `logprob=-1.147`, `no_speech=0.054`, `comp=1.115` |
| `sample_2` | 89.29% / 42.47% | **Phonetic Devanagari hallucination on ECE terms** (garbled *"सिग्नल प्रोपगेट"* into gibberish and misheard *"एडिटिव गॉसियन नॉइज़"*) | `...एडिटिव गॉसियन नॉइज़ जिसे हम जनरली नॉइज़ी चैनल भी बोलते हैं, इसमें जब आपका सिग्नल प्रोपगेट` | `...आदितिप वाइत गोष्यन नौइज इसे हम जऩली नोइजी चनल भी लोते है। इस में जब आपका सिँंबगएण कष्चीख चर्टीक सियाद है` | `lang=hi (0.9949)`, `logprob=-0.900`, `no_speech=0.004`, `comp=2.034` |
| `overlapped_lecture_02` | 6.44% / 6.24% | **Overlapped-speech substitutions** (highest-WER English clip; errors occur during overlapping speaker segments later in the clip) | `like pet inspect, they can visualize very small quantities of tracer...` | `like pet inspect, they can visualize very small quantities of tracer...` *(diverges in overlapped segments)* | `lang=en (0.9992)`, `logprob=-0.113`, `no_speech=0.052`, `comp=1.770` |
| `lecture_06` | 3.41% / 2.13% | **Minor wording / pause sensitivity** (highest-WER clean English clip; slightly elevated `no_speech_prob` on pauses) | `our different properties and see whether they apply...` | `our different properties and see whether they apply...` | `lang=en (0.9976)`, `logprob=-0.104`, `no_speech=0.243`, `comp=1.793` |


## 3. Acoustic Failure Modes and Robustness Risks

The following failure modes are relevant to lecture transcription. Some are supported by observations in the current dataset, while others are documented as engineering risks requiring further validation.

| Failure Mode | Effect on Audio / ASR | Evidence in Current Dataset | Potential Mitigation |
| :--- | :--- | :--- | :--- |
| **Overlapping voices** | Simultaneous speakers mask each other's speech, causing word substitutions, missed words and unreliable segmentation. | `overlapped_lecture_02` shows transcription errors in overlapping speaker segments. However, simultaneous-speech ground truth has not been independently verified across the dataset. | Use overlap-aware segmentation and consider speaker separation or diarization. Preserve uncertain segments for human review. |
| **Heavy non-stationary noise** | Changing noise sources such as traffic, machinery and sudden impacts can mask speech. A fixed noise profile may fail to remove changing noise or may suppress useful speech frequencies. | Existing noise-added recordings do not establish denoising effectiveness under genuinely low-SNR conditions. | Evaluate on recordings with verified low SNR and changing background noise. Compare raw and processed transcription quality before enabling aggressive denoising. |
| **Soft-consonant muffling** | Low-energy consonants such as /s/, /f/ and /th/ can be masked by background noise, poor microphone response or compression. This can change technical terms and reduce word recognition accuracy. | Documented as a general acoustic risk; no isolated soft-consonant failure has yet been independently measured in the current dataset. | Avoid excessive denoising and filtering. Preserve high-frequency speech information and evaluate phoneme-sensitive transcription errors. |

### 3.1 Validation Limitations

- Overlapping-speech errors have been observed in an existing noisy lecture, but the dataset does not yet provide independently verified simultaneous-speech ground truth.
- Current noise-added recordings do not adequately demonstrate performance under genuinely low-SNR, non-stationary noise.
- Soft-consonant degradation remains a documented risk rather than a separately validated experimental finding.
- These failure modes should guide future dataset collection and evaluation, not be treated as proof that a particular mitigation is effective.


## 4. Key Takeaways for Next Stages
1. **Confidence Signals Work for Reliability Flagging (Week 3):** The two worst clips (`sample_4`, `sample_3`) both had `avg_logprob < -1.0` (`-2.511` and `-1.147`), and `sample_2` had elevated `compression_ratio` (`2.034`).
2. **Code-Switched Hindi + English Technical Terms Are the Main Bottleneck:** `faster-whisper` (`small`, `int8`) handles English Signals & Systems lectures well even with mild overlap (`1.31%` avg WER), but struggles heavily when Hindi explanations contain dense English communication-engineering terminology (`81.64%` avg WER).
