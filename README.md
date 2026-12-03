# Gugluu 0.3.0

**Gugluu** is a local, console-based **semantic file search engine** written in C++20.

Instead of matching keywords, Gugluu understands the *meaning* of your query. You point it at a folder, it reads every supported text file, converts the text into numerical vectors (embeddings) with a neural network, and then ranks your files by how close their meaning is to what you typed. Searching for `how to connect to a database` can surface a file that talks about `SQL connection strings` even if the exact words never appear.

Everything runs on your machine. No network access is needed after the one-time dependency setup, and no file contents leave your computer.

---

## Table of contents

1. [How it works at a glance](#how-it-works-at-a-glance)
2. [Features](#features)
3. [Project structure](#project-structure)
4. [Architecture](#architecture)
5. [The search pipeline in detail](#the-search-pipeline-in-detail)
6. [File ranking](#file-ranking)
7. [Index cache (`Data.gdata`)](#index-cache-datagdata)
8. [Configuration](#configuration)
9. [Building](#building)
10. [Running](#running)
11. [Known limitations](#known-limitations)
12. [Third-party components](#third-party-components)
13. [License](#license)

---

## How it works at a glance

```
 your folder                                                    your query
     │                                                              │
     ▼                                                              ▼
 scan files ──► tokenize ──► ONNX model ──► embeddings        tokenize ► embed
 (allowed         (BERT        (all-MiniLM-    (one 384-float        │
  extensions)    WordPiece)     L6-v2)          vector per chunk)    │
                                    │                                │
                                    ▼                                ▼
                             cached on disk              FAISS exact inner-product
                             (data/Data.gdata)  ───────►  search over all chunks
                                                                     │
                                                                     ▼
                                                  top 500 matching chunks
                                                                     │
                                                                     ▼
                                              group by file ► FileRanker score
                                                                     │
                                                                     ▼
                                                        top 10 files printed
```

Indexing is **incremental**: on later runs only new or modified files are re-embedded, and deleted files are dropped from the cache.

---

## Features

- **Semantic search** using the `all-MiniLM-L6-v2` sentence-transformer model (384-dimensional embeddings) running locally through ONNX Runtime.
- **Custom BERT WordPiece tokenizer** written from scratch in C++, using the model's own `vocab.txt`.
- **Chunk-level embeddings**: every file is split into sequences of up to 256 tokens, and each one gets its own vector.
- **Exact similarity search** with FAISS (`IndexFlatIP`) on L2-normalised vectors, which is equivalent to cosine similarity.
- **Multi-signal file ranking** that combines a file's best chunk, second-best chunk and overall average, rather than relying on one lucky match.
- **Incremental indexing** that detects changes by file size and last-modified time.
- **Persistent, crash-safe cache** written to a temporary file and atomically swapped in. It stores one section per indexed directory, so several directories can share one cache file.
- **Backward-compatible cache loading**: format versions 1 and 2 are read and upgraded to version 3 automatically.
- **Configurable file types** through a plain-text allow-list.
- **Defensive design**: embedding failures, partial scans and inaccessible files never corrupt or wipe the existing cache.
- **Cross-platform build** driven by Premake 5 (Windows, Linux, macOS paths are all present in the build scripts).

---

## Project structure

```text
Gugluu/
├── Gugluu/                         # The console application
│   └── src/
│       ├── Source.cpp              # main(): prompts, search loop, output
│       ├── core/
│       │   ├── Constants.h         # Sizes, cache file names, data-format version
│       │   ├── DataStructureDefinitions.h   # ChunkEmbeddings, TokenizedText alias
│       │   ├── pch.h / pch.cpp     # Precompiled header
│       │   └── utils.h             # Executable/workspace/resource path helpers, string utils
│       └── FileEmbeddings/
│           ├── DataLoader.h/.cpp   # Scanning, incremental indexing, cache load/save
│           ├── FileRecord.h/.cpp   # Metadata for one indexed file
│           └── FileRanker.h        # Turns chunk matches into a ranked file list
│
├── Semantic-engine/                # The ML engine, built as a shared library (DLL/.so/.dylib)
│   └── src/
│       ├── SemanticEngine.h/.cpp   # Public API (Tokenize, CreateEmbeddings, ...)
│       ├── Constants.h             # 256 tokens, 384 dims, batch size, model paths
│       ├── ResourcePath.h          # Locates the model/vocab files at runtime
│       ├── Tokenizer/              # BERT WordPiece tokenizer + chunking
│       ├── Embedding/              # ONNX Runtime session, mean pooling, normalisation
│       └── SimilarityModel/        # FAISS index wrapper
│
├── core/                           # Static library shared by both projects
│   └── src/
│       ├── Log.h/.cpp              # spdlog-based logger and LOG_* macros
│       └── Macros.h                # CORE_ASSERT, PRINT, vector stream operator
│
├── data/
│   └── AllowedFileTypes.txt        # Which file extensions get indexed
├── scripts/
│   └── setup_dependencies.py       # Downloads/builds dependencies, generates project files
├── Build/
│   ├── Build.bat                   # Windows launcher for the setup script
│   └── build.sh                    # Linux/macOS launcher for the setup script
├── Vendor/Bin/Premake/             # Bundled Premake 5 for Windows
├── premake5.lua                    # Build definition
└── LICENSE
```

`Semantic-engine/vendor/` and `core/vendor/` are **not** stored in Git. They are created by the setup script.

---

## Architecture

Gugluu is split into three projects, each with one job.

| Project | Type | Responsibility |
|---|---|---|
| `core` | Static library | Logging (`spdlog`) and the `CORE_ASSERT` macro that logs and throws on failed invariants. |
| `Semantic-engine` | Shared library | Everything machine-learning: tokenize text, produce embeddings, search vectors. Knows nothing about files. |
| `Gugluu` | Console app | Everything file-related: scanning folders, caching, ranking, user interaction. Knows nothing about how embeddings are made. |

### The engine's public API

The engine exposes exactly four functions in `Semantic-engine/src/SemanticEngine.h`:

```cpp
TokenizedText Tokenize(const std::string& text);
std::vector<float> CreateEmbeddings(const TokenizedText& tokens);
void InitializeSimilarityModel(const std::vector<float>& allEmbeddings);
std::vector<SimilarityResult> GetSimilarityMap(const std::vector<float>& queryEmbedding,
                                               std::size_t topK = 500);
```

- `TokenizedText` holds two parallel arrays, `InputIds` and `AttentionMask`. Their length is always a multiple of 256, i.e. a whole number of chunks.
- `SimilarityResult` is `{ ChunkIndex, Similarity }`.
- The namespace is spelled `SematicEngine` in the source, and `SemanticEngine` is provided as an alias so application code can use the correct spelling.

### Decoupling through callbacks

`DataLoader` never calls the engine directly. In `main()`, three lambdas are bound with `DataLoader::s_Bind(...)`:

1. **Initialize**: hands the full embedding array to `SemanticEngine::InitializeSimilarityModel` (builds the FAISS index).
2. **CreateEmbeddings**: wraps `SemanticEngine::CreateEmbeddings`.
3. **Tokenize**: wraps `SemanticEngine::Tokenize`.

This keeps the file/caching logic independent of the ML backend, so either side can be changed or tested without touching the other.

---

## The search pipeline in detail

### 1. Startup (`Source.cpp`)

1. Initialises the logger and binds the engine callbacks.
2. Asks for a directory: `Directory to index:`. An empty answer, or a path that is not a readable directory, logs an error and exits with code 1.
3. Calls `DataLoader::s_GetData(directory)`, which scans, embeds anything new or changed, saves the cache, and (re)builds the FAISS index if anything changed.
4. Enters the query loop (see [step 7](#7-query-time)). An empty query line quits.

### 2. Scanning (`DataLoader::UpdateData`)

- Walks the directory tree iteratively (a stack, not recursion).
- Only files whose lower-cased extension is in the allow-list are considered.
- **Symlinks to files** are followed. **Symlinks to directories are not traversed**, which avoids cycles.
- Paths are canonicalised so the same file reached twice is only processed once.
- Any unreadable entry is counted and logged rather than aborting the whole scan.

### 3. Change detection (`FileRecord::HasChanged`)

A known file is re-indexed only if its **size** or **last-write time** differs from what the cache recorded. Unchanged files cost nothing beyond a `stat` call.

### 4. Tokenization (`Semantic-engine/src/Tokenizer`)

The tokenizer reproduces what the model expects, in several stages:

1. **Normalise**: lower-case ASCII letters, collapse runs of spaces/tabs into one space, and collapse repeated newlines into a single newline (newlines are kept because they mark chunk boundaries).
2. **Pre-tokenize**: split on whitespace; every punctuation character becomes its own token; newlines become explicit markers.
3. **WordPiece**: for each word, find the longest vocabulary entry from the left; continuation pieces are looked up with the `##` prefix. A word longer than 100 characters, or one that cannot be fully matched, becomes `[UNK]`.
4. **Chunk and convert**: tokens become vocabulary IDs and are grouped into chunks of at most **254 content tokens**. Each chunk is wrapped as `[CLS] … [SEP]` and padded with `[PAD]` to exactly **256** positions. The attention mask is `1` for real tokens and `0` for padding.

A chunk is closed early at every **newline** and at every **`.` token**, so chunks follow lines and sentences rather than being cut at arbitrary token counts.

### 5. Embedding (`Semantic-engine/src/Embedding`)

- All newly tokenized files in a scan are concatenated and embedded in **one batch run**, not file by file.
- `ONNX` owns a single, lazily created ONNX Runtime session for `model.onnx`. It feeds `input_ids`, `attention_mask` and an all-zero `token_type_ids` in mini-batches of up to **32 chunks** and reads `last_hidden_state` with shape `[batch, 256, 384]`.
- `CreateEmbeddingsImpl` then converts per-token output into one vector per chunk:
  1. **Mean pooling** over only the tokens where the attention mask is 1 (padding is ignored).
  2. **L2 normalisation**, so each vector has length 1.
- The result is a flat `std::vector<float>` of `chunkCount × 384` values.

### 6. Similarity index (`Semantic-engine/src/SimilarityModel`)

- `FAISS::s_Initialize` validates the array, normalises each vector again for safety, and builds a fresh `faiss::IndexFlatIP`. This is an exact, brute-force inner-product index. On unit vectors, inner product equals cosine similarity.
- The index lives in memory only. It is rebuilt from the cached embeddings on each run that changed any data (the first run of every session always builds it).

### 7. Query time

For every query typed at the prompt:

1. Tokenize the query. If no tokens come out, a warning is printed and the prompt returns.
2. Embed it into one 384-float vector.
3. Ask FAISS for the **500 most similar chunks** across the whole index (`c_TopMatchedChunks`).
4. Pass those chunk matches to `FileRanker::s_Rank`.
5. Print the **top 10 files** with their rank score.

Because all state is already in memory after startup, repeated queries are fast. Only the first query of a session pays the indexing cost.

---

## File ranking

Search results come back as *chunks*, but you want *files*. `FileRanker` bridges the two.

The global chunk index is mapped to its owning file through the `owner` array inside `ChunkEmbeddings` (`owner[chunkIndex] == fileId`). For each file, the ranker collects, from among the 500 matched chunks:

- `best`: the highest chunk similarity,
- `secondBest`: the second-highest,
- `sum`: the total of all matched similarities.

Then:

```
mean = sum / (total number of chunks in the file)
rank = 0.5 × best + 0.3 × secondBest + 0.2 × mean
```

Why this shape:

- **Best chunk (50%)**: a file is relevant if *some part* of it is strongly on-topic.
- **Second-best chunk (30%)**: rewards files that stay on-topic in more than one place, so a single accidental match matters less.
- **Mean (20%)**: divided by the file's *total* chunk count, so a file where only 1 chunk in 400 matched is gently penalised against a short, focused file.

Details worth knowing:

- Chunks that did not make the top 500 contribute 0 to the mean. A file with unmatched chunks has its negative similarities clamped to 0.
- A file with no matched chunks at all scores 0 and sorts to the bottom.
- Ties keep their original order (`stable_sort`).
- If a matched chunk points to an owner that does not exist, a `std::logic_error` is thrown. This would indicate a corrupted index.

---

## Index cache (`Data.gdata`)

The cache lets Gugluu skip re-embedding files that have not changed.

**Location:** `data/Data.gdata` in the repository root. The root is found by walking upward from the current working directory until a folder containing `premake5.lua` and `Gugluu/src` is found. **Run Gugluu from inside the repository tree**, otherwise it cannot locate the workspace and stops with an error.

**Format 3** is a human-inspectable text file:

```text
GUGLUU_DATA 3 <nextFileId> <sectionCount>
INDEX 1 "<parent directory>" <startLine> <endLine> <fileCount>
INDEX 2 ...
DATA
<id> "<path>" <sizeBytes> <lastModifiedTicks> <chunkCount>
384 <v1> <v2> ... <v384>        <- one line per chunk
384 <v1> <v2> ... <v384>
<id> "<path>" ...
```

- One **section per indexed directory**. Indexing another folder adds or updates only that folder's section and leaves the others untouched.
- The `INDEX` lines are a table of contents with line ranges, which the loader validates strictly (no gaps, no overlaps, no duplicate directories, counts must match).
- Embeddings are printed with `max_digits10` precision so they round-trip exactly.
- Loading rejects non-finite values, wrong dimensions, duplicate paths and malformed headers with a clear error.

**Safe saving:** the new cache is written to `Data.gdata.tmp`, flushed and closed, then atomically moved over the real file (`MoveFileExW` with write-through on Windows, `rename` elsewhere). A crash mid-save cannot leave a half-written cache.

**Update rules** (`UpdateData`):

| Situation | Behaviour |
|---|---|
| New file | Gets a fresh ID, is embedded, and appended. |
| Changed file (size or time differs) | Its old chunks are replaced in place. |
| Unchanged file | Skipped entirely. |
| File no longer on disk | Removed, but **only if the whole scan completed without errors**. |
| Embedding step fails or returns the wrong number of floats | Error is logged, **old cache is kept as is**. |

**Legacy support:** caches in format 1 or 2, and caches stored beside the executable (from earlier versions), are detected, loaded, and rewritten as format 3 into `data/`. The old file is then removed.

To force a full re-index, delete `data/Data.gdata`. The file is regenerable local data, not a portable backup. It is excluded from Git (`*.gdata`).

---

## Configuration

### Allowed file types

`data/AllowedFileTypes.txt` lists which extensions are indexed, one per line:

```text
.h
.hpp
.c
.cpp
.py
.js
.java
.txt
.md
.json
.xml
.css
.html
```

Rules:

- Each entry must begin with `.` and contain only letters, digits, `_` or `-`.
- Matching is case-insensitive.
- Blank lines and lines starting with `#` are ignored.
- An invalid entry, or an empty list, is a hard error that names the file and the problem.
- The build copies this file into a `data/` folder beside the executable. At runtime it is looked up there first, then in the repository.

### Tuning constants

| Constant | Value | File |
|---|---|---|
| Max sequence length (tokens per chunk) | 256 | `Semantic-engine/src/SemanticEngine.h` |
| Embedding dimensions | 384 | `Semantic-engine/src/SemanticEngine.h` |
| ONNX batch size | 32 chunks | `Semantic-engine/src/Constants.h` |
| Max characters per word before `[UNK]` | 100 | `Semantic-engine/src/Constants.h` |
| Chunks retrieved per query | 500 | `Gugluu/src/Source.cpp` |
| Files printed per query | 10 | `Gugluu/src/Source.cpp` |
| Rank weights | 0.5 / 0.3 / 0.2 | `Gugluu/src/FileEmbeddings/FileRanker.h` |

The sequence length and dimensions are tied to the `all-MiniLM-L6-v2` model. Changing them without changing the model will not work.

---

## Building

### Requirements

- A C++20 compiler (Visual Studio 2026 or 2022 on Windows; GCC/Clang on Linux/macOS)
- **Python 3.8+** (the setup script uses only the standard library)
- **CMake** (used once to build FAISS and OpenBLAS from source)
- Internet access the first time dependencies are fetched

Windows x64 is the default platform (Premake is bundled and the default generator is Visual Studio 2026). The build scripts also contain Linux and macOS paths (x86_64 and ARM64).

### Steps

1. Clone the repository and check out this version:

   ```bash
   git clone https://github.com/Harshitgupta-dev/Gugluu.git
   cd Gugluu
   git checkout version-0.3.0
   ```

2. Run the setup launcher from anywhere:

   - Windows: `Build\Build.bat`
   - Linux/macOS: `sh Build/build.sh`

   You can pass a generator directly (`vs2026`, `vs2022`, `gmake`, `xcode4`, `codelite`). Without one, the script shows a menu with a sensible default for your OS.

3. Open the generated project and build **Debug** or **Release**:
   - Visual Studio: open `Gugluu.slnx` (or `.sln` for VS 2022). Gugluu is already set as the startup project.
   - `gmake`: run `make config=release` (or `debug`) from the repository root.

> The setup script **does not compile** the application. It prepares dependencies and generates project files; you compile afterwards.

### What the setup script installs

All downloads are pinned to exact versions and checked against SHA-256 hashes where available:

| Component | Version |
|---|---|
| ONNX Runtime (via the official NuGet package) | 1.31.1 |
| `all-MiniLM-L6-v2` model, tokenizer files and `vocab.txt` | pinned Hugging Face revision |
| FAISS (built from source) | 1.15.1 |
| OpenBLAS (built from source) | 0.3.34 |
| spdlog | 1.17.0 |
| Premake | 5.0.0-beta8 |

Anything already present and valid is left alone, so re-running the script is cheap.

### Build output

Binaries go to `Bin/<Config>-<os>-<arch>/Gugluu/`. The post-build steps place everything the program needs next to the executable:

- `Semantic-engine.dll` (or `.so` / `.dylib`)
- the ONNX Runtime libraries
- `Semantic-engine/vendor/Model/` (the model and vocabulary)
- `data/AllowedFileTypes.txt`

On Linux and macOS the executable is linked with an `rpath` of its own folder, so it finds the shared libraries without extra environment variables.

---

## Running

Start the program (from inside the repository tree) and answer the two prompts. Gugluu does **not** take a command-line argument; the directory is entered interactively.

```text
Directory to index: C:\Users\me\Documents\notes
[12:01:05] CORE: ...                        <- log output while indexing
Search query (leave blank to quit): how do I reverse a linked list
Top matching files:
1. C:\Users\me\Documents\notes\data-structures.md (similarity rank: 0.6312)
2. C:\Users\me\Documents\notes\lab\linked_list.cpp (similarity rank: 0.5874)
...
Search query (leave blank to quit):
```

- The first run on a large folder takes a while because every chunk must pass through the neural network. Later runs only process changes.
- You can ask as many queries as you like in one session. A blank line exits.
- Scores are weighted similarity values from the [ranking formula](#file-ranking); higher is better. They are for ordering and are not percentages.

(Output above is illustrative; the exact log lines and numbers depend on your data.)

---

## Known limitations

These come directly from how the current code works:

- **Queries should be a single sentence.** A query containing a period or newline in the middle is split into several chunks, but the similarity search expects exactly one query vector. This raises an assertion, which is caught at the top level and ends the program with an error. Remove internal periods from the query (a trailing one is fine).
- **ASCII-oriented text handling.** The tokenizer works on bytes, so non-ASCII characters are not segmented or lower-cased like a full Unicode BERT tokenizer would, and words containing them will often map to `[UNK]`. English/ASCII text and source code work best.
- **Small chunks.** Because chunks end at every sentence and line, a file produces many short sequences, each padded to 256 positions. This improves precision but makes indexing slower and the cache larger than fixed-size chunking would.
- **One directory per run.** The loader is created once per process, so to search a different folder, restart the program. Other directories' cached sections are preserved.
- **Whole-index rebuild.** When anything changes, the FAISS index is rebuilt from all cached embeddings. Search is exact and brute-force, which is fine for personal-scale folders but not designed for millions of chunks.
- **Plain-text cache.** `Data.gdata` is easy to inspect but large, and slower to load than a binary format.
- **Results show paths and scores only**, not the matching text.
- **Run from inside the repository.** The cache path and some resources are located relative to the workspace root.
- **No automated tests** are included in this version.

---

## Third-party components

- [ONNX Runtime](https://onnxruntime.ai/): neural network inference
- [FAISS](https://github.com/facebookresearch/faiss): vector similarity search
- [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS): linear algebra backend for FAISS
- [spdlog](https://github.com/gabime/spdlog): logging
- [Premake 5](https://premake.github.io/): build-file generation
- [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): embedding model and vocabulary

Each is distributed under its own license.

---

## License

Gugluu is released under the MIT License. See [`LICENSE`](LICENSE) for details.
