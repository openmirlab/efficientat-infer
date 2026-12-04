# EfficientAT mn04 JavaScript entry

Standalone browser inference from canonical **mono float32 PCM at 32000 Hz**.
The package owns native pre-emphasis/STFT/Kaldi log-mel, ONNX inference and result
interpretation. The host supplies file decoding, downmixing, resampling and its
own `onnxruntime-web` module/WASM setup. No Python bridge, bundler, build or npm
publication of this module is required. Python remains a separate entry with its
existing mn10 default; this JS entry deliberately supports mn04 only.

## Install from source

Clone the public repository and select the reviewed source revision given with
your model handoff. Copy the runtime files and full third-party notices together:

```sh
git clone https://github.com/openmirlab/efficientat-infer.git
cd efficientat-infer
git checkout "$EFFICIENTAT_SOURCE_REVISION"
mkdir -p ../my-app/public/vendor/efficientat
cp js/index.js js/index.d.ts js/artifacts.js js/frontend.js js/spectral.js \
  js/package.json js/THIRD_PARTY_NOTICES.md ../my-app/public/vendor/efficientat/
cd ../my-app
npm install --save-exact onnxruntime-web@1.23.2
mkdir -p public/vendor/ort
cp -R node_modules/onnxruntime-web/dist/. public/vendor/ort/
```

Serve the host over HTTPS or localhost: model integrity verification requires
Web Crypto. No registry package named `@openmirlab/efficientat-infer` is implied
by the source package metadata. The complete ORT distribution copy is the tested
simple route; the browser fetches only assets needed by its selected provider.

During publication preparation `ARTIFACTS` is `null`, so supply an explicit
four-asset manifest. A finalized immutable HF pin is filled into `artifacts.js`
before the default hosted route is declared ready. For a local verified export,
serve `efficientat-mn04.onnx`, `frontend.json`, `labels.json`, and `mids.json`
under `/models/efficientat/`; construct `model-assets.json` from that export's
`verification.json` file hashes. The development consumer helper below performs
this configuration and copy step, and that complete route is tested.

The manifest shape is `{model, frontend, labels, mids}`, each a
`{url, sha256}` pair. To mirror or override any URL, provide its explicit expected
SHA-256 too. A URL without a matching hash is rejected before model work.

## Minimal browser use

This runnable example analyzes a generated one-second tone. Replace that array
with host-decoded mono 32 kHz PCM for real input; relabeling another sample rate
does not resample its samples.

```html
<script src="/vendor/ort/ort.min.js"></script>
<script type="module">
  import {createEfficientAT, ARTIFACTS} from '/vendor/efficientat/index.js';
  ort.env.wasm.wasmPaths = '/vendor/ort/';
  ort.env.wasm.numThreads = 1;
  const artifacts = ARTIFACTS ?? await (await fetch('/model-assets.json')).json();
  const tagger = createEfficientAT({ort, artifacts});
  const audio = Float32Array.from({length: 32000}, (_, i) =>
    0.1 * Math.sin(2 * Math.PI * 440 * i / 32000));
  try {
    const result = await tagger.analyze(audio);
    console.log(result.rankedTags.slice(0, 5));
    console.log(result.scores.length, result.embedding.length); // 527, 384
  } finally {
    await tagger.dispose();
  }
</script>
```

## Results and options

`scores[i]`, `labels[i]` and `mids[i]` have the native 527-class AudioSet CSV order.
Scores are independent sigmoid values, not a softmax or calibrated confidence.
`rankedTags` uses stable descending score order. `embedding` contains 384 native
unnormalized pooled backbone features, with no text alignment or normalization.
There are no event timestamps. `outputSemantics()` exposes those meanings without
loading weights. `artifactSha256` records the exact effective graph, DSP and
vocabulary identities alongside each result.

Every result describes the whole supplied input, including any explicit padding.
`analyze(audio, {padToSeconds:10})` right-pads a shorter clip to ten seconds using
native round-half-even sample counts. A target shorter than the input raises.
Omitting the option performs no padding or implicit ten-second windowing. Changing
padding can change rankings. File decoding and resampling are never implicit here.

`audio` records the original and model sample counts, input duration, sample rate
and padding. Inputs must be finite nonempty Float32Arrays, with more than 513
model samples after optional padding. This validates the native frontend boundary;
it does not claim useful recognition accuracy on every tiny input.

The first analysis downloads and hashes all four assets, validates the model
tensor contract and creates one session. Later calls reuse the assets and model.
`dispose()` releases resident resources and can be called repeatedly; a later
`analyze()` loads again. Results retain owned arrays after disposal. Concurrent
analysis/disposal calls reject; serialize operations on one instance. A failed
download/load permits retry. `status` is `idle`, `busy`, or `ready`.

`fetch`, `executionProviders`, and default `onProgress` can be passed at creation.
Per-call `onProgress` overrides the callback; stages are `download`, `frontend`
and `inference`. `signal` supports abortable fetches and checks before/after
frontend and ONNX work. Synchronous DSP and an already-running ONNX kernel are
not interrupted; a result is suppressed when abortion is observed afterward.
DOM-free modules can be hosted by a Worker, but Worker execution/cancellation has
not been independently verified. Only Chromium CPU WASM with ORT-Web 1.23.2 has
been tested; no mobile, other browser/provider, streaming or accuracy claim follows.

## Developer verification and clean-consumer route

Generate exports and independent native fixtures outside the checkout:

```sh
python -m pip install '.[dev,onnx]'
python tools/export_onnx.py /path/to/export canonical-music.wav
python tools/prepare_browser_fixtures.py \
  --fixture-dir /path/to/licensed-librosa-cache --output /path/to/fixtures
node tools/prepare_js_consumer.mjs /path/to/consumer /path/to/export \
  /path/to/fixtures node_modules/onnxruntime-web/dist
```

The two source recordings, exact identities and license-text URLs are pinned by
the native fixture tool. Canonical PCM, models and reference arrays remain local.
The helper copies exactly the runtime sources/notices, verified model assets,
generated fixtures and supplied ORT distribution into a fresh consumer directory,
dereferencing runtime symlinks so the copied assets are independent. Repeating the
setup refreshes that selected consumer safely.
Serve that directory over localhost and open `index.html`; wait for `window.done`
and inspect `window.result`. The actual copied public entry must pass all 14
fixtures plus session reuse, disposal/reload and pre-abort checks. It compares
all scores, embeddings, top-1 and top-5 against a fresh unpatched native session.
The 300-second case repeats a source excerpt and is a scaling test, not another
independent song. Node lifecycle tests use explicit download/ORT sentinels:

Once the pinned HF default is installed, `?hosted=1` exercises that default route
instead of the explicit local model manifest; `?case=song-0.25s` selects a recovery
smoke. Neither query changes the public entry or its numeric contract.

```sh
node --test js/tests/*.test.js
EFFICIENTAT_TEST_ONNX_MODEL=/path/to/export/efficientat-mn04.onnx \
  python -m pytest -q tests/test_export_onnx.py
```

The optional real-graph test adds an actual score-bias node, verifies the gate
fails and proves a prior destination's sentinel bytes are unchanged. The
ordinary Python suite guards original bit-exact fixtures by their recorded
Torch build; an expected environment skip is not a newly verified exact match.

## Credit and license

Model research and weights: Florian Schmid, Khaled Koutini and Gerhard Widmer,
[EfficientAT](https://github.com/fschmid56/EfficientAT). Repository MIT plus the
[author's checkpoint clarification](https://github.com/fschmid56/EfficientAT/issues/44#issuecomment-5576247702)
is the documented model-distribution basis. The release does not carry a separate
checkpoint LICENSE. Preserve the full [third-party notices](THIRD_PARTY_NOTICES.md),
including native TorchAudio frontend math, the audiorective-derived FFT, vocabulary
attribution and the host's separately installed ONNX Runtime notices.
