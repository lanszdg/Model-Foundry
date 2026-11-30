# Bundled third-party components

Model Foundry is independent of the projects listed below. Their names identify the source of bundled components, not endorsement.

| Component | Pinned version | License and source |
| --- | --- | --- |
| @ltd/j-toml / Ajv standalone validator | 1.38.0 / 8.20.0 | [Bundled licenses](native-toml-LICENSE); [parser](https://github.com/LongTengDao/j-toml), [Ajv](https://github.com/ajv-validator/ajv) |
| Cosmos structured TOML / JSON schema derived from upstream Pydantic models | a3fb34690e157972a9d04244c11b16022c9d6479 | Copyright 2026 NVIDIA; [OpenMDW-1.1](cosmos-config-OpenMDW-LICENSE), [source](https://github.com/NVIDIA/cosmos-framework/tree/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/configs/toml_config) |
| Cosmos vision SFT data decisions, packing and flow loss reference | a3fb34690e157972a9d04244c11b16022c9d6479 | Copyright 2026 NVIDIA; [OpenMDW-1.1](cosmos-config-OpenMDW-LICENSE), [data source](https://github.com/NVIDIA/cosmos-framework/tree/a3fb34690e157972a9d04244c11b16022c9d6479/cosmos_framework/data/generator); ports and reference scope in v45 documentation |
| Hugging Face Tokenizers.js | 0.2.0 | Apache-2.0; [license](hf-tokenizers-LICENSE), [source](https://github.com/huggingface/tokenizers.js) |
| Hugging Face Jinja | 0.5.13 | MIT; [license](hf-jinja-LICENSE), [source](https://github.com/huggingface/huggingface.js/tree/main/packages/jinja) |
| GraphQL.js | 17.0.2 | MIT; [license](graphql-LICENSE), [source](https://github.com/graphql/graphql-js) |
| MLflow frontend and GraphQL schema | 3.18.0 | Apache-2.0; [license](mlflow-LICENSE), [source](https://github.com/mlflow/mlflow/tree/v3.18.0/mlflow/server/js) |
| MuJoCo JavaScript bindings and single-thread WASM kernel | 4.0.1 | Apache-2.0; [license](mujoco-LICENSE), [source](https://github.com/google-deepmind/mujoco) |

The MLflow distribution assets are unchanged after decompression. Its distributed JavaScript license notices remain in the asset bundle. The transport adapter, local service implementation, iframe bootstrap and vocabulary projection are Model Foundry code. The Jinja interpreter has one documented extension for `unique(case_sensitive=..., attribute=...)`; upstream chat template text is not rewritten.

Tokenizer data and chat templates retain their model repositories, pinned revisions, original file SHA256 values and download locations in [the source inventory](../docs/原生Tokenizer来源.json). Each upstream repository retains its own model/data licensing terms. GR00T's gated text dependency was resolved only for three tokenizer/template files whose public Qwen Git blob IDs exactly match the dependency metadata; no gated weights are included. The inventory records both locations and the byte-identity evidence.

Canonical JSON serialization is used to pack tokenizer assets. Exported JSON preserves the upstream configuration and vocabulary; whitespace formatting differs from the original files. The HTML does not bundle pretrained model weights.

The v0.17 numerical operator implementations follow pinned DeepSeek inference, Hugging Face Transformers, SGLang and V-JEPA 2.1 source structures. No pretrained model weights are bundled. The Engram folding map and PCG64 multiplier data are derived from the pinned DeepSeek tokenizer/normalization procedure. Source URLs, revisions and SHA256 hashes are recorded in [the backbone source manifest](../docs/native-backbone-sources-v17.json). Optional independent reference tools fetch/use upstream source under its original notices; cached source and Python installations are excluded from the HTML and delivery archive.

## MuJoCo Live / C++ Studio (v0.25)

Official deployed single-thread Studio assets are packed unchanged after gzip decompression. Original URLs, byte lengths and SHA256 values are recorded in [the asset manifest](../docs/studio-live-assets-v25.json). The source revision is the identifier declared by the official Live page footer, **not** a reproducible-build attestation. The integrated iframe bootstrap, message bridge, project files, candidate handling and theory checks are Model Foundry code.

- MuJoCo / Studio: Apache-2.0, [license](mujoco-LICENSE), [declared source revision](https://github.com/google-deepmind/mujoco/tree/4ed093a9f06b170bd1564942fa37e1bb907d93e3).
- Studio transitive components: [complete upstream third-party notices](mujoco-studio-third-party.md), sourced from the official `mujoco_studio_wasm 4.0.1` wheel's `LICENSES_THIRD_PARTY.md`. This notice set includes Dear ImGui, Filament, Font Awesome 4.7.0, SDL2 and other dependencies; it is not a claim that the deployed binary has a complete independently reproduced SBOM.
- Atkinson Hyperlegible Next and Next Mono: SIL Open Font License 1.1, [Next license](atkinson-next-OFL.txt), [Mono license](atkinson-mono-OFL.txt). Official font repositories: [Next](https://github.com/googlefonts/atkinson-hyperlegible-next/tree/5d633f80fc654ef5fffa7cfc257528685158dcef), [Mono](https://github.com/googlefonts/atkinson-hyperlegible-next-mono/tree/154d50362016cc3e873eb21d242cd0772384c8f9).
- Emscripten runtime: [MIT / NCSA notices](emscripten-LICENSE); bundled libc: [musl copyright and licenses](musl-COPYRIGHT).

No upstream endorsement or permission to use upstream trademarks is implied.


fflate 0.8.3：MIT，来自 https://registry.npmjs.org/fflate/-/fflate-0.8.3.tgz ，原始 UMD SHA256 462ef8041fc970e3615a20a9dd2b2e3047a073b2da729ef4f02b634bba8b7b83，完整许可证见 fflate-LICENSE。用于内部文件压缩，原版软件资源保留各自来源。

## PEP 440 version rules

`src/vendor/pep440.js` bundles @renovatebot/pep440 6.0.1 (Apache-2.0). Its license and verified package provenance are in `third-party/pep440/`. CUDA local versions use these Python package version semantics.
