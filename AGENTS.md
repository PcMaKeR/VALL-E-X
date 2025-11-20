# AGENTS.md - AI Agent Development Log

## Project Overview

**VALL-E X** is an open-source implementation of Microsoft's VALL-E X zero-shot text-to-speech (TTS) model. This project enables multilingual speech synthesis and voice cloning capabilities across English, Chinese, and Japanese languages.

---

## Initial Setup (October 8, 2024)

### Commit: `9eb8061` - "ignored directory"
**Author**: PcMaKeR  
**Date**: October 8, 2024

This commit represents the initial project setup and integration of the VALL-E X codebase into the repository.

#### Major Components Added

**Core Architecture**
- **Transformer Models**: Two-stage transformer architecture for phoneme-to-acoustic and coarse-to-fine token generation
  - Phoneme to acoustic tokens: 150M parameters with causal attention
  - Coarse to fine tokens: 150M parameters with non-causal attention
- **Model Files**: 
  - `models/vallex.py` - Main VALL-E X model implementation (853 lines)
  - `models/transformer.py` - Transformer architecture (394 lines)
  - `models/visualizer.py` - Model visualization utilities

**Data Pipeline**
- `data/collation.py` - Data collation for batch processing
- `data/datamodule.py` - PyTorch Lightning data module (419 lines)
- `data/dataset.py` - Dataset implementation for training/inference
- `data/fbank.py` - Filterbank feature extraction (212 lines)
- `data/tokenizer.py` - Audio tokenization utilities

**Neural Network Modules**
- `modules/transformer.py` - Custom transformer layers (683 lines)
- `modules/activation.py` - Activation functions (612 lines)
- `modules/scaling.py` - Scaling mechanisms for stable training (1,401 lines)
- `modules/optim.py` - Custom optimizers (1,105 lines)
- `modules/embedding.py` - Embedding layers
- `modules/scheduler.py` - Learning rate schedulers

**Multilingual Support (G2P Tools)**
- `utils/g2p/english.py` - English grapheme-to-phoneme conversion (188 lines)
- `utils/g2p/japanese.py` - Japanese G2P (154 lines)
- `utils/g2p/mandarin.py` - Chinese G2P (326 lines)
- `utils/g2p/cleaners.py` - Text cleaning utilities
- `utils/g2p/symbols.py` - Phoneme symbol definitions
- BPE tokenizers: `bpe_1024.json` and `bpe_69.json`

**NLTK Tokenizers**
- Integrated Punkt sentence tokenizers for 18 languages:
  - English, Chinese, Japanese, German, French, Spanish, Italian, Portuguese
  - Russian, Polish, Czech, Danish, Dutch, Norwegian, Swedish, Finnish
  - Estonian, Greek, Slovene, Turkish, Malayalam
- Both Python 2 and Python 3 compatible versions included

**Voice Presets (35 presets)**
- **Acoustic presets**: `acou_1-4.npz`
- **Emotion presets**: `amused.npz`, `anger.npz`, `disgust.npz`, `neutral.npz`, `sleepiness.npz`
- **Character voices**: `paimon.npz`, `bronya.npz`, `fuxuan.npz`, `yaesakura.npz`, `rosalia.npz`
- **Named voices**: `alan.npz`, `babara.npz`, `dingzhen.npz`, `esta.npz`, `seel.npz`, `cafe.npz`
- **Corpus-based**: `librispeech_1-4.npz`, `vctk_1-4.npz`
- **Cross-lingual**: `en2zh_tts_1-4.npz`, `zh2en_tts_1-4.npz`

**Audio Prompts**
- English prompts: `en-1.wav`, `en-2.wav`
- Japanese prompts: `ja-1.wav`, `ja-2.ogg`
- Chinese prompts: `zh-1.wav`, `zh-2.wav`

**User Interface**
- `launch-ui.py` - Gradio-based web UI (629 lines)
- Provides accessible interface for non-technical users
- Supports voice cloning, preset selection, and multilingual synthesis

**Utility Functions**
- `utils/generation.py` - Audio generation pipeline (276 lines)
- `utils/prompt_making.py` - Voice prompt creation (117 lines)
- `utils/sentence_cutter.py` - Text segmentation utilities
- `utils/symbol_table.py` - Symbol table management (287 lines)
- `utils/download.py` - Model checkpoint downloading

**Documentation**
- `README.md` - Comprehensive English documentation (355 lines)
- `README-ZH.md` - Chinese documentation (342 lines)
- `model-card.md` - Detailed model specifications
- `examples.py` - Usage examples
- `descriptions.py` - Feature descriptions

**Configuration & Setup**
- `requirements.txt` - Python dependencies including:
  - PyTorch ecosystem: `torch`, `torchvision`, `torchaudio`
  - Audio processing: `soundfile`, `encodec`, `vocos`
  - Text processing: `pypinyin`, `pyopenjtalk-prebuilt`, `eng_to_ipa`
  - ML utilities: `openai-whisper`, `tokenizers`, `nltk`
  - Web UI: `gradio==3.41.2`
- `.gitignore` - Excluding runtime files, logs, cache directories
- `LICENSE` - MIT License

---

## Key Features Implemented

### 1. Multilingual Text-to-Speech
- Supports English, Chinese (Mandarin), and Japanese
- High-quality speech synthesis with natural prosody
- Rule-based G2P conversion for accurate phoneme generation

### 2. Zero-Shot Voice Cloning
- Clone voices from 3-10 second audio samples
- Preserves speaker characteristics: tone, pitch, emotion, prosody
- Maintains acoustic environment (background noise, music)

### 3. Speech Emotion Control
- Synthesize speech matching the emotion of acoustic prompts
- Pre-built emotion presets: amused, anger, disgust, neutral, sleepy

### 4. Cross-Lingual Speech Synthesis
- Generate speech in languages different from the speaker's native language
- Maintains speaker identity across language boundaries
- Accent control capabilities

### 5. Acoustic Environment Preservation
- Adapts to the acoustic environment of input prompts
- Works with non-pristine audio samples
- Maintains consistent audio characteristics

---

## Technical Architecture

### Model Pipeline
1. **Input Processing**: Text → G2P Tool → IPA phonemes
2. **AR Model (Causal)**: Phonemes → First EnCodec codebook (coarse tokens)
3. **NAR Model (Non-causal)**: Phonemes + Coarse tokens → 7 fine codebooks
4. **Decoder**: 8 EnCodec codebooks → Waveform (via Vocos decoder)

### Key Design Decisions
- **EnCodec Integration**: Using Facebook's EnCodec for audio tokenization
- **Vocos Decoder**: Replaced original EnCodec decoder for improved quality
- **Two-Stage Generation**: Autoregressive + Non-autoregressive for balance of quality and speed
- **Rule-Based G2P**: Maintains control and predictability for multilingual support

---

## Hardware Requirements

- **Minimum VRAM**: 6GB GPU memory
- **Compatible GPUs**: Most NVIDIA GPUs with CUDA 11.7 - 12.0
- **CPU Support**: Full CPU inference support (slower)
- **Framework**: PyTorch 2.0+

---

## Model Specifications

| Component | Parameters | Attention Type | Output Vocab Size |
|-----------|-----------|----------------|-------------------|
| G2P Tool | - | - | 69 |
| Phoneme → Coarse | 150M | Causal | 1 × 1,024 |
| Coarse → Fine | 150M | Non-causal | 7 × 1,024 |

---

## Usage Patterns

### Basic Text-to-Speech
```python
from utils.generation import generate_audio, preload_models, SAMPLE_RATE
preload_models()
audio_array = generate_audio("Hello, world!")
```

### Voice Cloning
```python
from utils.prompt_making import make_prompt
make_prompt(name="custom_voice", audio_prompt_path="voice.wav")
audio_array = generate_audio("Text to speak", prompt="custom_voice")
```

### Cross-Lingual & Code-Switching
```python
text = "[EN]Hello[EN] [ZH]你好[ZH] [JA]こんにちは[JA]"
audio_array = generate_audio(text, language='mix')
```

---

## Known Limitations

1. **Training Code**: Not included (available in lifeiteng's vall-e repository)
2. **Language Support**: Limited to English, Chinese, and Japanese
3. **Audio Length**: Best performance under 22 seconds (prompt + generation)
4. **No Special Tokens**: Cannot generate music or sound effects (unlike Bark)
5. **Manual Language Tags**: Code-switching requires manual language annotation

---

## Project Comparison

**vs. Bark**:
- ✅ 3× smaller model size
- ✅ 4× faster inference
- ✅ Better quality on Chinese & Japanese
- ✅ Cross-lingual speech without foreign accent
- ✅ Easier voice cloning workflow
- ❌ Fewer supported languages
- ❌ No music/sound effect generation

---

## Future Development Areas

Based on TODO items in README:
- [ ] Fine-tuning capabilities for better voice adaptation
- [ ] Batch scripts for non-Python users
- [ ] Additional language support
- [ ] Performance optimizations for longer text generation
- [ ] Enhanced UI features

---

## Project Status

**Current State**: Production-ready, actively maintained  
**Model Release**: August 2023  
**Last Updated**: October 8, 2024  
**License**: MIT License  
**Repository Structure**: Complete and well-organized

---

## Community Resources

- **Demo Page**: https://plachtaa.github.io/
- **HuggingFace Space**: Available for online testing
- **Google Colab**: Notebook available for experimentation
- **Discord**: Active community support channel
- **Model Checkpoint**: Hosted on Google Drive and HuggingFace

---

## Development Notes

### Recent Updates (from README)
- **2023.09.10**: Added AR decoder batch decoding for stability
- **2023.08.30**: Replaced EnCodec decoder with Vocos (quality improvement)
- **2023.08.23**: Added long text generation support
- **2023.08.20**: Added Chinese README
- **2023.08.14**: Released pretrained checkpoint

### Code Quality
- Well-structured with clear separation of concerns
- Comprehensive documentation in both English and Chinese
- Extensive example code and usage demonstrations
- Modular design for easy extension and customization

---

## References

- **Original Paper**: [VALL-E X: Multilingual Text-to-Speech Synthesis and Voice Cloning](https://arxiv.org/pdf/2303.03926)
- **Related Work**: 
  - [lifeiteng's vall-e](https://github.com/lifeiteng/vall-e) - Training implementation
  - [Bark](https://github.com/suno-ai/bark) - Alternative TTS model
  - [EnCodec](https://github.com/facebookresearch/encodec) - Audio codec
  - [Whisper](https://github.com/openai/whisper) - Speech recognition for transcription

---

*This document tracks the development and evolution of the VALL-E X implementation. It will be updated as new commits and features are added to the repository.*
