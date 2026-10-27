#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * Launch Services expects an app bundle's CFBundleExecutable to be a Mach-O
 * executable.  Keep the flexible environment discovery in launcher.zsh, but
 * enter it through this tiny native executable so Finder can launch the app.
 */
int main(int argc, char *argv[]) {
    uint32_t executable_size = PATH_MAX;
    char executable_path[PATH_MAX];

    if (_NSGetExecutablePath(executable_path, &executable_size) != 0) {
        fprintf(stderr, "Cell Universe Studio launcher path is too long.\n");
        return 126;
    }

    char resolved_path[PATH_MAX];
    if (realpath(executable_path, resolved_path) == NULL) {
        fprintf(stderr, "Cannot resolve launcher path: %s\n", strerror(errno));
        return 126;
    }

    char *macos_component = strrchr(resolved_path, '/');
    if (macos_component == NULL) {
        fprintf(stderr, "Cannot find app bundle from launcher path.\n");
        return 126;
    }
    *macos_component = '\0';

    char script_path[PATH_MAX];
    int written = snprintf(
        script_path,
        sizeof(script_path),
        "%s/../Resources/launcher.zsh",
        resolved_path
    );
    if (written < 0 || (size_t)written >= sizeof(script_path)) {
        fprintf(stderr, "Cell Universe Studio script path is too long.\n");
        return 126;
    }
    if (access(script_path, R_OK) != 0) {
        fprintf(stderr, "Cannot read app launcher script: %s\n", script_path);
        return 126;
    }

    char **shell_argv = calloc((size_t)argc + 2, sizeof(char *));
    if (shell_argv == NULL) {
        fprintf(stderr, "Cannot allocate app launcher arguments.\n");
        return 126;
    }
    shell_argv[0] = "/bin/zsh";
    shell_argv[1] = script_path;
    for (int index = 1; index < argc; ++index) {
        shell_argv[index + 1] = argv[index];
    }
    shell_argv[argc + 1] = NULL;

    execv(shell_argv[0], shell_argv);
    fprintf(stderr, "Cannot start app launcher: %s\n", strerror(errno));
    free(shell_argv);
    return 126;
}
