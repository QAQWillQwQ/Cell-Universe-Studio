/* Preserve the instruction location when Python's last frame is Qt's event
 * loop and macOS has reached its crash-report quota. Symbol lookup and Mach-O
 * parsing happen at load time, never inside the signal handler. */
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/ucontext.h>
#include <unistd.h>
#include <uuid/uuid.h>

#define MAX_IMAGES 4096
typedef struct {
    _Atomic bool loaded;
    uintptr_t base, end;
    char name[128];
    uuid_string_t uuid;
} CodeImage;
static CodeImage images[MAX_IMAGES];
static _Atomic unsigned image_count;
static pthread_once_t images_once = PTHREAD_ONCE_INIT;
static volatile sig_atomic_t fault_fd = -1;
static struct sigaction previous_segv, previous_bus;
_Static_assert(ATOMIC_BOOL_LOCK_FREE == 2 && ATOMIC_INT_LOCK_FREE == 2,
               "Crash reporting requires signal-safe atomic reads");

static void image_loaded(const struct mach_header *header, intptr_t slide) {
    if (header->magic != MH_MAGIC_64) return;
    const struct load_command *command = (const void *)((const struct mach_header_64 *)header + 1);
    const struct uuid_command *uuid = NULL;
    const struct segment_command_64 *text = NULL;
    for (uint32_t i = 0; i < header->ncmds; ++i) {
        if (command->cmd == LC_UUID) uuid = (const void *)command;
        if (command->cmd == LC_SEGMENT_64) {
            const struct segment_command_64 *segment = (const void *)command;
            if (strcmp(segment->segname, "__TEXT") == 0) text = segment;
        }
        command = (const void *)((const char *)command + command->cmdsize);
    }
    if (!text) return;
    unsigned index = atomic_fetch_add(&image_count, 1);
    if (index >= MAX_IMAGES) return;
    CodeImage *image = &images[index];
    image->base = text->vmaddr + slide;
    image->end = image->base + text->vmsize;
    if (uuid) uuid_unparse_lower(uuid->uuid, image->uuid);
    Dl_info info;
    if (dladdr(header, &info) && info.dli_fname) {
        const char *name = strrchr(info.dli_fname, '/');
        strlcpy(image->name, name ? name + 1 : info.dli_fname, sizeof(image->name));
    }
    atomic_store(&image->loaded, true);
}

static void image_unloaded(const struct mach_header *header, intptr_t slide) {
    (void)slide;
    unsigned count = atomic_load(&image_count);
    for (unsigned i = 0; i < count && i < MAX_IMAGES; ++i) {
        if (atomic_load(&images[i].loaded) && images[i].base == (uintptr_t)header)
            atomic_store(&images[i].loaded, false);
    }
}

static void track_images(void) {
    _dyld_register_func_for_add_image(image_loaded);
    _dyld_register_func_for_remove_image(image_unloaded);
}

static void literal(const char *text) {
    size_t length = 0;
    while (text[length]) ++length;
    (void)write(fault_fd, text, length);
}

static void hex_address(uintptr_t address) {
    char digits[2 + sizeof(address) * 2] = {'0', 'x'};
    for (size_t i = sizeof(digits); i > 2; --i) {
        digits[i - 1] = "0123456789abcdef"[address & 15];
        address >>= 4;
    }
    (void)write(fault_fd, digits, sizeof(digits));
}

static void code_address(uintptr_t address) {
    hex_address(address);
    unsigned count = atomic_load(&image_count);
    for (unsigned i = 0; i < count && i < MAX_IMAGES; ++i) {
        const CodeImage *image = &images[i];
        if (atomic_load(&image->loaded) && address >= image->base && address < image->end) {
            literal(" "); literal(image->name); literal(" uuid="); literal(image->uuid);
            literal(" base="); hex_address(image->base);
            literal(" offset="); hex_address(address - image->base);
            break;
        }
    }
}

static void fault_location(int sig, siginfo_t *info, void *context) {
    const ucontext_t *state = context;
    literal(sig == SIGBUS ? "\nNative SIGBUS address=" : "\nNative SIGSEGV address=");
    hex_address((uintptr_t)info->si_addr);
    if (state && state->uc_mcontext) {
#if defined(__arm64__)
        literal("\nPC "); code_address(__darwin_arm_thread_state64_get_pc(state->uc_mcontext->__ss));
        literal("\nLR "); code_address(__darwin_arm_thread_state64_get_lr(state->uc_mcontext->__ss));
#elif defined(__x86_64__)
        literal("\nPC "); code_address(state->uc_mcontext->__ss.__rip);
#endif
    }
    literal("\n");
    /* Returning from a synchronous hardware fault retries the original PC
     * under the previous handler, retaining its context and Python stack. */
    sigaction(sig, sig == SIGBUS ? &previous_bus : &previous_segv, NULL);
    if (info->si_code <= 0 || info->si_code >= SI_USER) raise(sig);
}

__attribute__((visibility("default")))
int CGSInstallFaultLocation(int fd) {
    if (fault_fd >= 0 || fd < 0) return 0;
    pthread_once(&images_once, track_images);
    struct sigaction action = {0};
    action.sa_sigaction = fault_location;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&action.sa_mask);
    fault_fd = fd;
    if (sigaction(SIGSEGV, &action, &previous_segv) == 0) {
        if (sigaction(SIGBUS, &action, &previous_bus) == 0) return 1;
        sigaction(SIGSEGV, &previous_segv, NULL);
    }
    fault_fd = -1;
    return 0;
}

__attribute__((visibility("default")))
void CGSRemoveFaultLocation(void) {
    if (fault_fd < 0) return;
    struct sigaction current;
    if (!sigaction(SIGSEGV, NULL, &current) && current.sa_sigaction == fault_location)
        sigaction(SIGSEGV, &previous_segv, NULL);
    if (!sigaction(SIGBUS, NULL, &current) && current.sa_sigaction == fault_location)
        sigaction(SIGBUS, &previous_bus, NULL);
    fault_fd = -1;
}
