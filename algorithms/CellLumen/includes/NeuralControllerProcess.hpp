#pragma once
#include <cerrno>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__) || defined(__linux__)
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

namespace NeuralControllerProcess {

// Each invocation owns a fresh directory. Never reuse artifacts from an earlier
// inference request, even if a process was killed or two requests start together.
inline std::filesystem::path createWorkDirectory(const std::filesystem::path &parent) {
    std::filesystem::create_directories(parent);
#if defined(__APPLE__) || defined(__linux__)
    std::string pattern=(std::filesystem::absolute(parent)/"run_XXXXXX").string();
    std::vector<char> temporary(pattern.begin(),pattern.end());temporary.push_back('\0');
    char *created=mkdtemp(temporary.data());
    if (!created) throw std::runtime_error("Cannot create neural work directory");
    return created;
#else
    std::random_device random;
    for (int attempt = 0; attempt < 128; ++attempt) {
        const auto path = std::filesystem::absolute(parent) /
            ("run_" + std::to_string(random()) + "_" + std::to_string(random()));
        std::error_code error;
        if (std::filesystem::create_directory(path, error)) return path;
        if (error && error != std::errc::file_exists)
            throw std::runtime_error("Cannot create neural work directory: " + error.message());
    }
    throw std::runtime_error("Cannot allocate a unique neural work directory");
#endif
}

// Windows CRT argument parsing treats backslashes before a quote specially.
// Quoting every argument also preserves empty strings, spaces and trailing '\'.
inline std::wstring quoteWindowsArgument(const std::wstring &argument) {
    std::wstring result = L"\"";
    std::size_t slashes = 0;
    for (const wchar_t ch : argument) {
        if (ch == L'\\') {
            ++slashes;
        } else {
            result.append(ch == L'"' ? slashes * 2 + 1 : slashes, L'\\');
            result.push_back(ch);
            slashes = 0;
        }
    }
    result.append(slashes * 2, L'\\');
    result.push_back(L'"');
    return result;
}

#if defined(_WIN32)
namespace detail {
struct Handle {
    HANDLE value = nullptr;
    explicit Handle(HANDLE handle = nullptr) : value(handle) {}
    ~Handle() { if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value); }
    Handle(const Handle &) = delete;
    Handle &operator=(const Handle &) = delete;
};
inline std::wstring wideUtf8(const std::string &value) {
    if (value.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
        value.data(), static_cast<int>(value.size()), nullptr, 0);
    if (!size) throw std::runtime_error("Neural process argument is not valid UTF-8");
    std::wstring result(size, L'\0');
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(),
        static_cast<int>(value.size()), result.data(), size))
        throw std::runtime_error("Cannot convert neural process argument");
    return result;
}
inline std::runtime_error windowsError(const char *operation) {
    return std::runtime_error(std::string(operation) + ", Windows error=" +
        std::to_string(GetLastError()));
}
}
#endif

inline void run(const std::vector<std::string> &arguments, int timeoutSeconds) {
    if (timeoutSeconds <= 0) throw std::runtime_error("Invalid neural timeout");
    if (arguments.empty() || arguments.front().empty())
        throw std::runtime_error("Missing neural executable");
    if (!std::filesystem::u8path(arguments.front()).is_absolute())
        throw std::runtime_error("Neural executable must use an absolute path");
    for (const auto &argument : arguments) {
        if (argument.find('\0') != std::string::npos)
            throw std::runtime_error("Invalid NUL in neural process argument");
    }
#if defined(_WIN32)
    const auto executable = detail::wideUtf8(arguments.front());
    std::wstring command;
    for (const auto &argument : arguments) {
        if (!command.empty()) command.push_back(L' ');
        command += quoteWindowsArgument(detail::wideUtf8(argument));
    }
    // No command shell, no PATH lookup, and no inherited parent handles.
    // The job owns Python and its children so a timeout cannot leave workers.
    detail::Handle job(CreateJobObjectW(nullptr, nullptr));
    if (!job.value) throw detail::windowsError("Cannot create neural process job");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job.value, JobObjectExtendedLimitInformation,
                                 &limits, sizeof(limits)))
        throw detail::windowsError("Cannot configure neural process job");
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr,
                        FALSE, CREATE_SUSPENDED | CREATE_NO_WINDOW,
                        nullptr, nullptr, &startup, &process))
        throw detail::windowsError("Cannot start configured Python");
    detail::Handle child(process.hProcess);
    detail::Handle thread(process.hThread);
    if (!AssignProcessToJobObject(job.value, child.value)) {
        const auto error = detail::windowsError("Cannot own neural process tree");
        TerminateProcess(child.value, 1);
        WaitForSingleObject(child.value, INFINITE);
        throw error;
    }
    if (ResumeThread(thread.value) == static_cast<DWORD>(-1))
        throw detail::windowsError("Cannot resume neural process");
    const auto start = std::chrono::steady_clock::now();
    while (true) {
        const auto wait = WaitForSingleObject(child.value, 50);
        if (wait == WAIT_OBJECT_0) break;
        if (wait == WAIT_FAILED) throw detail::windowsError("Neural process wait failed");
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > timeoutSeconds) {
            TerminateJobObject(job.value, 1);
            WaitForSingleObject(child.value, INFINITE);
            throw std::runtime_error("Neural runtime timed out; original baseline preserved");
        }
    }
    DWORD exitCode = 1;
    if (!GetExitCodeProcess(child.value, &exitCode))
        throw detail::windowsError("Cannot read neural exit code");
    if (exitCode != 0)
        throw std::runtime_error("Neural runtime failed; inspect response.json");
#elif defined(__APPLE__) || defined(__linux__)
    std::vector<char *> argv; for (const auto &argument : arguments) argv.push_back(const_cast<char *>(argument.c_str())); argv.push_back(nullptr);
    posix_spawn_file_actions_t actions; posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawnattr_t attributes; posix_spawnattr_init(&attributes);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP); posix_spawnattr_setpgroup(&attributes, 0);
    pid_t pid = 0; const int error = posix_spawn(&pid, argv[0], &actions, &attributes, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions); posix_spawnattr_destroy(&attributes);
    if (error) throw std::runtime_error("Cannot start configured Python, errno=" + std::to_string(error));
    const auto start = std::chrono::steady_clock::now(); int status = 0;
    while (true) {
        const auto waited = waitpid(pid, &status, WNOHANG);
        if (waited == pid) break;
        if (waited < 0 && errno != EINTR) throw std::runtime_error("waitpid failed");
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > timeoutSeconds) {
            kill(-pid, SIGKILL); while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            throw std::runtime_error("Neural runtime timed out; original baseline preserved");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) throw std::runtime_error("Neural runtime failed; inspect response.json");
#else
    throw std::runtime_error("Unsupported neural process platform");
#endif
}
}
