# Notices and attributions

AI Voice Check is released under the GPL-3.0 (see [LICENSE](LICENSE)). It uses the following third-party works.

## Models

| Model | Use | Licence | Source |
| --- | --- | --- | --- |
| UTMOS22 (strong learner) | Thorough mode. Converted to ONNX (by OpenVoiceOS) and further quantized by `tools/quantize_utmos.py` | MIT | <https://github.com/sarulab-speech/UTMOS22> |
| Distill-MOS | Quick mode. Exported to ONNX by `tools/export_distillmos.py` | MIT | <https://github.com/microsoft/Distill-MOS> |
| DNSMOS P.835 | Background-noise and speech-quality scores | CC BY 4.0 (Microsoft) | <https://github.com/microsoft/DNS-Challenge> |

Model files are generated at build time from the pinned sources in [tools/models.lock.json](tools/models.lock.json). They are not stored in git.

## Runtime

- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT), vendored into the deployed site at build time.

## Example audio (`site/examples/`)

| Clip | Source | Licence |
| --- | --- | --- |
| Audiobook reader, Another audiobook reader | [LibriSpeech](https://www.openslr.org/12) volunteer readers from LibriVox | CC BY 4.0 |
| Phone call | [PolyAI MINDS-14](https://huggingface.co/datasets/PolyAI/minds14) | CC BY 4.0 |
| AI voice 1, AI voice 2 | [Piper](https://github.com/rhasspy/piper) (MIT) with the `en_GB-alba-medium` voice, trained on the CSTR Alba dataset (University of Edinburgh) | CC BY 4.0 |

The example clips were trimmed and re-encoded to FLAC (`tools/make_examples.py`). The two AI sentences are original text written for this project.
