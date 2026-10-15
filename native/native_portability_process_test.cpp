#include "NeuralControllerProcess.hpp"
#include <fstream>
#include <iostream>
#include <iterator>

namespace fs = std::filesystem;
void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
template<class Callback> void requireFailure(Callback callback, const char *message) {
    bool failed = false;
    try { callback(); } catch (const std::runtime_error &) { failed = true; }
    require(failed, message);
}

int main(int argc, char **argv) {
    fs::path work;
    try {
        require(argc == 2, "Python executable argument required");
        const std::string python = argv[1];
        require(fs::is_regular_file(fs::u8path(python)), "Python does not exist");
        using namespace NeuralControllerProcess;
        require(quoteWindowsArgument(L"") == L"\"\"", "Empty argument quoting failed");
        require(quoteWindowsArgument(L"a b") == L"\"a b\"", "Space argument quoting failed");
        require(quoteWindowsArgument(L"a\"b") == L"\"a\\\"b\"", "Quote escaping failed");
        require(quoteWindowsArgument(L"C:\\test\\") == L"\"C:\\test\\\\\"", "Trailing backslash escaping failed");
        work = createWorkDirectory(fs::temp_directory_path() / "cell_lumen_process_tests");
        const auto nested = createWorkDirectory(work / fs::u8path(u8"team spaces 测试"));
        const auto second = createWorkDirectory(work / fs::u8path(u8"team spaces 测试"));
        require(nested != second, "Work directories must be unique");
        const auto output = nested / fs::u8path(u8"arguments 测试.txt");
        const std::vector<std::string> expected{"", "a b", "quote\"inside", "trailing\\", "$HOME; & echo", u8"细胞"};
        std::vector<std::string> arguments{python, "-E", "-B", "-c",
            "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('\\n'.join(sys.argv[2:]), encoding='utf-8')",
            output.u8string()};
        arguments.insert(arguments.end(), expected.begin(), expected.end());
        run(arguments, 10);
        std::ifstream input(output, std::ios::binary);
        const std::string content((std::istreambuf_iterator<char>(input)), {});
        std::string expectedContent;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (i) expectedContent += '\n';
            expectedContent += expected[i];
        }
        require(content == expectedContent, "Subprocess changed arguments or Unicode path");
        requireFailure([&]{ run({}, 10); }, "Empty arguments accepted");
        requireFailure([&]{ run({"python"}, 10); }, "Relative executable accepted");
        requireFailure([&]{ run({python}, 0); }, "Invalid timeout accepted");
        requireFailure([&]{ run({python, std::string("x\0y", 3)}, 10); }, "NUL argument accepted");
        requireFailure([&]{ run({(work / "missing-python").u8string()}, 10); }, "Missing executable accepted");
        requireFailure([&]{ run({python, "-c", "raise SystemExit(7)"}, 10); }, "Nonzero exit accepted");
        const auto marker = work / "child_survived.txt";
        requireFailure([&]{ run({python, "-E", "-B", "-c",
            "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',\"import pathlib,time,sys; time.sleep(2); pathlib.Path(sys.argv[1]).write_text('orphan')\",sys.argv[1]]); time.sleep(10)",
            marker.u8string()}, 1); }, "Timeout did not stop process");
        std::this_thread::sleep_for(std::chrono::milliseconds(1300));
        require(!fs::exists(marker), "Child process survived timeout");
        fs::remove_all(work);
        std::cout << "Native process contract passed: exact arguments, Unicode, failures, timeout and child cleanup\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        if (!work.empty()) fs::remove_all(work);
        return 1;
    }
}
