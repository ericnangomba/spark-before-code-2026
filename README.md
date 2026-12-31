# The Spark Before the Code

An interactive 2026 archive by Eric Nang’omba for the [DEV New Year Challenge](https://dev.to/challenges/new-year-2026-12-30).

Instead of browsing a portfolio, step into 8 illustrative everyday problems, inspect the evidence and choose a response. The animated hero wheel uses the real project marks as navigation: hover or focus to enlarge the actual logo and project brief into a central panel roughly twice the question circle’s width, then select it to open its field situation. Motion can be paused and honours reduced-motion preferences. Each decision reveals the corresponding project milestone and a principle for 2027. Export a personal playbook after exploring the lab.

Case situations are illustrative; selected code milestones are real. This is not a record of actual customers, admissions, tender outcomes, payments, savings or municipal rebates.

## Run locally

Open `public/index.html` in a modern browser, or serve the public folder with `python3 -m http.server 8000 --directory public`. No external resources, backend, credentials, payments or analytics are required. Decisions stay in browser-local storage and can be reset or exported.

## Verify

Run `npm test` with Node.js. The simulated DOM regression covers all 24 choices, clues, progress, export, reload, reset and chronological records. It is not a substitute for visual browser and device checks.

## Deploy

Netlify's publish directory is `public`; `npm test` validates the build. The code in this repository is the standalone archive, not the original applications.

## Google AI: semantic Signal Bridge

The archive uses **Google EmbeddingGemma 2** to generate semantic vectors for each fixed situation, each decision and five lenses. Embeddings are produced on CPU before deployment, not by a live generative API. The browser calculates cosine similarity between the selected lens and the visitor's choice embeddings (or overview embeddings until a situation is explored). The resulting ranked connections are not correctness judgments. No visitor data leaves the browser, and there is no per-visit model/API cost.

Model: [Google EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), Apache 2.0. The build uses the [surus-ai INT8 ONNX conversion](https://huggingface.co/surus-ai/embeddinggemma-2-onnx/tree/ebaf47a27f242c9afc7d8647c68a544742dce04d), pinned revision and SHA-256 verified. The upstream model and conversion are credited; the repository does not redistribute model weights. See the [Google developer guide](https://developers.googleblog.com/en/embeddinggemma-2-the-developer-guide/).

Model regeneration (optional, not needed to run/deploy):
- Download the pinned model and tokenizer from the conversion repository into a local folder; see exact SHA-256 hashes in `scripts/build_signal_index.py`.
- Install `onnxruntime==1.23.2 tokenizers==0.22.1 numpy==2.6.0` in an isolated Python environment.
- Run `python scripts/build_signal_index.py --model-dir /path/to/model --archive public/index.html --output signal-index.json` and replace the content of the `signal-index` JSON script element with the generated JSON. No model is downloaded or executed by Netlify.

Individual decision reveals also compare that choice's vector to each still-unexplored overview, offering one related route instead of forcing a fixed chronology. Visitors may ignore that suggestion; the regular next and revisit controls remain. Models help discover semantic connections, not determine truth, eligibility, or competence.

## Visual identities

The eight field exhibits use the existing projects’ marks and brand-derived palettes, with original case-specific SVG illustrations. The PayMerch Mobile logo was supplied by the project owner. The remaining marks are from the corresponding project assets: Pamchenga app icon, Fit Before Dispatch PWA doorway mark, TenderAgent wordmark, IAG Cape Town Grocery Deals app icon, eCardWallet logo, STVS crest and LeakRecover app icon. They identify the work and do not indicate an endorsement or a live transaction. Project marks remain the property of their respective owners.

The 37 fixed input texts are encoded into 256-dimensional vectors (the index is embedded in `public/index.html`). On a fresh route, PayMerch decision B suggests “The hidden clause”; decision A instead suggests “The vanished receipt.” Both are semantic journeys, not grading decisions.

The hero and branded exhibit share inline display assets to eliminate separate logo requests. Three larger PNGs are resized and encoded as WebP; the eight original source marks are preserved in public/assets. Their combined display bytes drop from 638,706 to 109,063 (not a measurement of network latency).
