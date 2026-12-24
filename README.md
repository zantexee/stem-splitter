# Voice Splitter

Separates the voice from the background music (or into 4 stems: vocals, drums, bass, other), entirely in the browser.
It's a static site: no server and no uploads, so it can be hosted for free on GitHub Pages.

## How it works

- **Model:** [HTDemucs v4](https://github.com/facebookresearch/demucs) by Meta (MIT license), using the ONNX export from
  [webnn/stem-separator](https://huggingface.co/webnn/stem-separator) (MIT). The ~170 MB model is downloaded from Hugging Face
  on first use and cached in the browser.
- **Runtime:** [ONNX Runtime Web](https://onnxruntime.ai) from the jsDelivr CDN. It uses WebGPU when available
  and falls back to single-threaded CPU (WASM), which is much slower.
- **Signal processing** (`dsp.js`): STFT/iSTFT, normalization and overlap-add, adapted from Microsoft's
  [WebNN stem-separator demo](https://github.com/microsoft/webnn-developer-preview/tree/main/demos/stem-separator) (MIT).
  "Background" = drums + bass + other summed.

| File | Purpose |
|---|---|
| `index.html`, `style.css`, `app.js` | UI: file loading/decoding, progress, players, downloads |
| `worker.js` | Model download + cache, WebGPU/CPU session, runs the separation off the main thread |
| `dsp.js` | HTDemucs pre/post-processing and the segment loop |
| `wav.js` | WAV encoder and waveform peaks |
| `models/htdemucs_fwd_63.onnx` | Short-segment model graph for phones; uses the same downloaded weights |
| `tools/shorten_model.py` | Makes that graph from the original ONNX export |

## Phones and tablets

The original model works on 7.8 s of audio at a time and peaks at about 2.5 GB of memory, which makes iPhone Safari
reload the page or show "A problem repeatedly occurred". Phones and tablets therefore use the same model on 1.5 s pieces.
On two test songs this changed the separation quality by about 0.2 dB. Computers still use the full-length model.

When you change a `.js` file, raise the `?v=` number in `index.html`, `app.js` and `worker.js`, so browsers don't mix
old and new files.

## Run locally

Any static server works, e.g.:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000. Opening `index.html` directly as a `file://` won't work, because module workers need a server.

## Deploy to GitHub Pages

1. Create a new repository on GitHub and push these files to the `main` branch (root of the repo).
2. In the repo, go to **Settings → Pages → Build and deployment**, choose **Deploy from a branch**, then select `main` and `/ (root)`.
3. After a minute the site is live at `https://<your-username>.github.io/<repo-name>/`.

## Limits

- Best in Chrome, Edge or Safari with WebGPU. CPU mode works, but can take several minutes per song.
- Very long files (over ~15 min) need a lot of memory. Split them if the tab crashes.
- Output is 16-bit 44.1 kHz stereo WAV.
