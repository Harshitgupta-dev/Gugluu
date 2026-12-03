# Gugluu 0.2.0

Gugluu 0.2.0 is a native Windows 64-bit, console-based semantic file search engine written in C++20.

It recursively indexes files in a selected directory, generates sentence embeddings with the `all-MiniLM-L6-v2` ONNX model, and ranks matching files with cosine similarity. Gugluu uses a custom BERT WordPiece tokenizer and ONNX Runtime; it is not a keyword-only search implementation.

## What Gugluu does

1. Accepts a directory to index as a command-line argument or prompts for one.
2. Recursively scans regular files and supported symlinks.
3. Reads file text and filters files by extensions in `AllowedFileTypes.txt`.
4. Splits text into 256-token chunks and creates a 384-dimensional embedding for each chunk.
5. Prompts for a search query and creates an embedding for it.
6. Computes cosine similarity with each indexed file's averaged embedding.
7. Prints the highest-ranked files, up to 10 results.

## Project structure

```text
Gugluu
├── core/
│   ├── src/       # Reusable logging and assertion utilities
│   └── vendor/    # spdlog
├── Gugluu/
│   └── src/       # Application and file-indexing code
├── Semantic-engine/
│   ├── src/       # Tokenizer, embeddings, similarity model, and DLL API
│   └── vendor/    # ONNX Runtime, FAISS, OpenBLAS, and model assets
├── scripts/
│   └── setup_dependencies.py
├── Build/
├── data/
│   └── AllowedFileTypes.txt
├── premake5.lua
└── Vendor/Bin/Premake/
```
Premake builds `core` as a static library, `Semantic-engine` as a DLL, and links both into Gugluu. The DLL exports its C++ API in the `SematicEngine` namespace from `Semantic-engine/src/SemanticEngine.h`.

The setup script downloads and SHA-256 verifies:

- ONNX Runtime 1.31.1 for Windows x64
- `all-MiniLM-L6-v2/model.onnx`
- The matching vocabulary and tokenizer assets
- Builds FAISS and OpenBLAS used by the program
- Installs spdlog under `core/vendor` for the reusable core library

## Setup and build

Run `Build/Build.bat` on Windows or `Build/build.sh` on Linux/macOS. The setup script ensures the vendor dependencies are present under `Semantic-engine/vendor`, then invokes Premake directly to generate project files. It prompts for the platform's generator; you can also pass a Premake action such as `vs2026`, `vs2022`, `gmake`, `xcode4`, or `codelite` to `scripts/setup_dependencies.py`.

## Run Gugluu

Pass a directory as the first argument:

```bat
Bin\Release-windows-x86_64\Gugluu\Gugluu.exe "C:\path\to\folder"
```

You may also run it without arguments and enter the directory when prompted:

```text
Directory to index: C:\path\to\folder
Search: find notes about databases
Indexing files...
Top 10 matches:
C:\path\to\folder\database-notes.txt (score: 0.873412)
C:\path\to\folder\overview.md (score: 0.724891)
Searched 42 files.
Completed in 1250 ms.
```

Only one directory argument is accepted. Running with more than one argument exits with a usage error.

## Indexed file types

`data/AllowedFileTypes.txt` controls extension filtering. The default configuration includes source code, text, Markdown, JSON, XML, CSS, and HTML files:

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

Each configured extension must start with `.` and contain only letters, digits, `_`, or `-`. Lines beginning with `#` are ignored.

## Embeddings
Files are break into chunks of 256 tokens and then converted into 384 dimensional vector as embeddings. then cosine similarity is used and most relevant files are found by considering the similarity of those chunks to the query ranking them.

## Cache behavior
The cache is written to the repository's top-level `data/Data.gdata`, not beside the executable. Format 3 stores a line-indexed section for each parent directory, so indexing another directory adds or updates its section without replacing other directories' embeddings. Each section stores file paths, sizes, modification times, IDs, and embeddings; missing entries are removed only from the directory currently scanned.

Formats 1 and 2 are read as legacy single-directory caches and rewritten as format 3 the next time indexing saves successfully. Caches from prior versions beside the executable or in its `data` folder are detected and migrated to the repository's `data/Data.gdata`. Delete `data/Data.gdata` to force a fresh index. If the cache reports an invalid format or invalid embeddings, delete it and rerun Gugluu.
# Gugluu

Gugluu is a local semantic file-search application written in C++20. It creates text embeddings with the all-MiniLM-L6-v2 ONNX model and ranks files by cosine similarity.

## Requirements

- Windows x64
- Visual Studio 2026 with the C++ desktop workload
- Python 3.8 or newer available as `python` on `PATH` (the setup script uses only the standard library)
- Internet access the first time dependencies need to be restored

Premake 5 and its `vs2026` generator are included in `Vendor/Bin/Premake` alongside the Premake license.

## Generate and build

From the repository root, run `Build/Build.bat` on Windows, or `Build/build.sh` on Linux/macOS. The launcher runs `scripts/setup_dependencies.py` first to verify and install missing dependencies into `Semantic-engine/vendor` and `core/vendor`. The setup script uses the pinned all-MiniLM-L6-v2 model revision, ONNX Runtime 1.31.1, and platform-specific FAISS/OpenBLAS builds; downloaded archives are verified before installation. Existing valid files are left in place. The vendor directories are intentionally excluded from Git, so a fresh clone must run setup before building.

After dependency setup succeeds, the script invokes Premake's selected action to generate the project files directly from `premake5.lua`. The Windows default is Visual Studio 2026 (`vs2026`); Premake writes Gugluu as the solution's default startup project, independent of project order. If Visual Studio has already saved a different startup choice for this solution, select Gugluu once in Solution Explorer; that per-user choice is kept in Visual Studio's local solution state and is not changed by regeneration. Build the Debug or Release configuration. The build produces `Semantic-engine.dll` beside Gugluu and copies the model assets and ONNX Runtime libraries there.

## Run

Run `Gugluu.exe [directory-to-index]`. If the directory is omitted, Gugluu prompts for it. Gugluu then prompts for a search query. The selected directory is scanned recursively; symbolic links to files are considered, but directory links are not traversed.

`data/AllowedFileTypes.txt` is stored in the repository during development and staged under `data` beside the executable during builds. Put one dot-prefixed extension per line (for example, `.cpp`). Blank lines and lines beginning with `#` are ignored. Extensions are matched case-insensitively. Missing or invalid configuration is reported as an error.

The `data/Data.gdata` index cache is stored in the repository's top-level `data` directory so it is easy to inspect and reset while developing. It supports multiple indexed parent directories and is regenerable local data; do not treat it as a portable backup.

## Current limitations

- Search and indexing run in one console process; there is no background watcher or interactive multi-query session.
- The current tokenizer is byte-oriented and is not a complete Unicode BERT tokenizer.
- The cache format is application-specific; format 1/2 caches are migrated to format 3 on save.
- Search results are ranked against an average normalized file embedding, so very long files are represented coarsely.
