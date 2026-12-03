#pragma once

#include <cstddef>
#include <cstdint>

#include "Semantic-engine/src/SemanticEngine.h"

namespace GugluuConstants
{
    inline constexpr std::size_t c_MaxSequenceLength =
        SemanticEngine::c_MaxSequenceLength;
    inline constexpr std::size_t c_EmbeddingDimensions =
        SemanticEngine::c_EmbeddingDimensions;
    inline constexpr std::size_t c_TopResultCount = 10;

    // Format 1 remains readable; new saves use format 2.
    inline constexpr std::uint32_t c_DataFormatVersion = 2;

    inline constexpr char c_AllowedFileTypesFileName[] = "AllowedFileTypes.txt";
    inline constexpr char c_DataFileName[] = "Data.gdata";
}
