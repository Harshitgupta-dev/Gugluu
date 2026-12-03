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

    // Formats 1 and 2 remain readable; new saves use format 3.
    inline constexpr std::uint32_t c_DataFormatVersion = 3;

    inline constexpr char c_DataDirectoryName[] = "data";
    inline constexpr char c_AllowedFileTypesFileName[] =
        "data/AllowedFileTypes.txt";
    inline constexpr char c_LegacyAllowedFileTypesFileName[] =
        "AllowedFileTypes.txt";
    inline constexpr char c_DataFileName[] = "Data.gdata";
}
