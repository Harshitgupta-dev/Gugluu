#pragma once

#include "pch.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#else
#include <unistd.h>
#endif

namespace SematicEngine::Internal
{
	inline std::filesystem::path ExecutableDirectory()
	{
#ifdef _WIN32
		std::vector<wchar_t> executablePath(32768);
		const DWORD pathLength = GetModuleFileNameW(
			nullptr,
			executablePath.data(),
			static_cast<DWORD>(executablePath.size()));
		CORE_ASSERT(
			pathLength != 0 && pathLength < executablePath.size(),
			"Unable to determine Gugluu's executable path.");
		executablePath.resize(pathLength);
		return std::filesystem::path(
			executablePath.begin(), executablePath.end()).parent_path();
#elif defined(__APPLE__)
		std::uint32_t pathLength = 1024;
		std::vector<char> executablePath(pathLength);
		int result = _NSGetExecutablePath(
			executablePath.data(), &pathLength);
		if (result != 0)
		{
			CORE_ASSERT(
				pathLength > executablePath.size(),
				"Unable to determine Gugluu's executable path size.");
			executablePath.resize(pathLength);
			result = _NSGetExecutablePath(
				executablePath.data(), &pathLength);
		}
		CORE_ASSERT(
			result == 0,
			"Unable to determine Gugluu's executable path.");
		return std::filesystem::weakly_canonical(
			std::filesystem::path(executablePath.data())).parent_path();
#else
		std::vector<char> executablePath(256);
		while (true)
		{
			const auto pathLength = readlink(
				"/proc/self/exe",
				executablePath.data(),
				executablePath.size());
			CORE_ASSERT(
				pathLength >= 0,
				"Unable to determine Gugluu's executable path.");
			if (static_cast<std::size_t>(pathLength) < executablePath.size())
			{
				executablePath.resize(static_cast<std::size_t>(pathLength));
				return std::filesystem::path(
					std::string(executablePath.begin(), executablePath.end()))
					.parent_path();
			}
			CORE_ASSERT(
				executablePath.size() <= 1024 * 1024,
				"Executable path exceeds the supported length.");
			executablePath.resize(executablePath.size() * 2);
		}
#endif
	}

	inline std::filesystem::path ResourcePath(
		const std::filesystem::path& a_RelativePath)
	{
		const std::filesystem::path executableResource =
			ExecutableDirectory() / a_RelativePath;
		if (std::filesystem::exists(executableResource))
			return executableResource;

		auto candidate = std::filesystem::current_path();
		while (!candidate.empty())
		{
			const std::filesystem::path resource = candidate / a_RelativePath;
			if (std::filesystem::exists(resource))
				return resource;

			const auto parent = candidate.parent_path();
			if (parent == candidate)
				break;
			candidate = parent;
		}

		CORE_ASSERT(
			false,
			"Unable to locate semantic engine resource: "
			<< a_RelativePath.string());
		return {};
	}
}
