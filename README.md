# AI Voice Check

A small, static web page that listens to a recording and tells you whether the voice **sounds natural or unusually "AI-polished"**. It runs entirely in your browser: nothing is uploaded, there is no server, and it can be hosted on GitHub Pages.

Live site (once Pages is enabled, see [Deploy](#deploy)): <https://sonia4na.github.io/AISpeechDetector/>

## What it can and cannot tell you

The tool scores speech quality with neural "MOS" models (UTMOS, Distill-MOS and DNSMOS). Modern text-to-speech is *cleaner than most real recordings*, so a very high score is a hint of AI polish, but it is **not proof**:

| Result | Meaning |
| --- | --- |
| 🟢 Sounds natural | Typical of ordinary human recordings. Does not prove the speaker is human, because good voice clones can pass. |
| 🟡 Very clean | Studio-quality human voices and modern AI voices both land here. |
| 🤖 AI-like polish | Score in the range neural TTS typically reaches (a hint, not proof; some studio recordings also score this high). |
| 🟠 Mixed signals / ⚪ Low quality | Naturalness is low or contradictory (robotic voice, heavy noise or codec damage). |
| ⚪ Can't tell | Too short, phone-quality (narrowband) or too noisy to judge. |

There is deliberately no red "fake" verdict. In our local benchmark (74 human and 52 synthetic clips) UTMOS ≥ 4.3 caught about 65 % of synthetic clips but also flagged about 20 % of studio-quality human recordings. Three off-the-shelf deepfake classifiers did not meet our accuracy bar, so v1 ships without one. Please do not use the result for accusations or legal decisions.

## How it works

1. The file (or microphone recording) is decoded in the browser and resampled to 16 kHz mono.
2. Silence is trimmed and up to three of the most speech-heavy 10 s chunks are scored (a short clip is scored whole).
3. A Web Worker runs the models with [onnxruntime-web](https://onnxruntime.ai/) (WebAssembly):
   - **Quick** mode: Distill-MOS (17 MB) and DNSMOS (1 MB). About 33 MB on first use including the runtime.
   - **Thorough** mode: adds UTMOS22 (119 MB int8 build). A one-time download that is cached in the browser, so later visits work offline.
4. Simple signal checks (narrowband audio, clipping, voiced duration) decide when the result is reliable.
5. `site/config/verdict.json` holds the thresholds and wording, so the rules are easy to adjust.

Model files are verified against a SHA-256 hash before use, and the "Delete downloaded models" button in the footer clears the cache.

## Develop

Requires Node.js 22+.

```bash
npm ci
npm test                 # unit tests (audio features, STFT golden values, verdict rules)
```

The browser also needs the ONNX models, which are build artifacts and are not stored in git. Build them once (CPU only, Python 3.10+):

```bash
python -m venv tools/.venv
tools/.venv/Scripts/activate                      # Linux/macOS: source tools/.venv/bin/activate
pip install torch==2.1.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r tools/requirements.txt
npm run models                                    # downloads pinned weights, converts and quantizes into build/models
```

Then:

```bash
npm run dev              # http://localhost:5173/ (serves site/, the node_modules runtime and build/models)
npm run build            # assemble the deployable site in dist/
npm run preview          # http://localhost:5173/AISpeechDetector/ (dist/ served under a Pages-style sub-path)
npm run test:integration # compares the JS pipeline against the Python reference (needs build/models and build/bench)
```

## Deploy

The site is deployed by GitHub Actions ([pages.yml](.github/workflows/pages.yml)): it builds the models, assembles `dist/` and publishes it to GitHub Pages. The 119 MB model is published as two parts (GitHub limits single files to 100 MB) and reassembled in the browser.

One-time setup in the repository: **Settings → Pages → Build and deployment → Source: GitHub Actions**. After that every push to `main` redeploys.

## Project layout

| Path | Purpose |
| --- | --- |
| `site/` | The static site: `index.html`, `css/`, `js/` (ES modules, no bundler), `config/verdict.json`, `examples/` |
| `site/js/audio` | Decoding, resampling, voice-activity detection, chunk planning, signal checks |
| `site/js/ml` | Worker, model cache, STFT front end for Distill-MOS, DNSMOS windows |
| `site/js/analysis` | Pipeline and verdict logic |
| `scripts/` | Dev server and site build |
| `tools/` | Python model conversion (`build_models.py`), parity checks, benchmark scripts |
| `tests/` | Unit tests and a JS-vs-Python integration test |

## Credits and licences

This project is released under the [GPL-3.0](LICENSE). Model, runtime and example-audio attributions are in [NOTICE.md](NOTICE.md).
