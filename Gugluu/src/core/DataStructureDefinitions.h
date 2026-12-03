#pragma once

#include <cstdint>
#include <vector>

#include "Macros.h"
#include "Gugluu/src/FileEmbeddings/FileRecord.h"
#include "Semantic-engine/src/SemanticEngine.h"

using SemanticEngine::TokenizedText;

inline std::ostream& operator<<(
    std::ostream& a_Os,
    const TokenizedText& a_Text)
{
    a_Os << "input IDs: " << a_Text.InputIds
        << " attention mask: " << a_Text.AttentionMask;

    return a_Os;
}

struct ChunkEmbeddings
{
    std::vector<float> embeddings;
    std::vector<std::uint64_t> owner;
};
