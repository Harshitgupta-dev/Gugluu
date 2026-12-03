#pragma once

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "Log.h"

#define PRINT(a_Message) \
    do { std::cout << a_Message << '\n'; } while (false)

#define CORE_ASSERT(a_Condition, a_Message) \
    do \
    { \
        if (!(a_Condition)) \
        { \
            std::ostringstream core_assert_message_stream; \
            core_assert_message_stream << a_Message; \
            const std::string core_assert_message = \
                std::string("Assertion failed: ") + #a_Condition + ": " + \
                core_assert_message_stream.str(); \
            LOG_ERROR("{}", core_assert_message); \
            throw std::runtime_error(core_assert_message); \
        } \
    } while (false)

template <typename T>
inline std::ostream& operator<<(std::ostream& a_Os, const std::vector<T>& a_Values)
{
    a_Os << '[';
    for (std::size_t index = 0; index < a_Values.size(); ++index)
    {
        if constexpr (std::is_same_v<T, std::string>)
            a_Os << '\"' << a_Values[index] << '\"';
        else
            a_Os << a_Values[index];

        if (index + 1 < a_Values.size())
            a_Os << ", ";
    }
    a_Os << ']';
    return a_Os;
}
